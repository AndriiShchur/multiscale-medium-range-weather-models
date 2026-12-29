"""Attribute the RMSE gain of a feedback correction to calibration or to calibrated skill.

VAL and TEST folders hold float arrays of shape (origin, lead, node), one variable, physical units:
  obs.npy  verifying values      clim.npy  climatology at each valid time and node (training years only)
  AR.npy   uncorrected rollout   <method>.npy  any others, e.g. ISRA, Direct, NullClim, NullShuf, Pers
Origins must be in time order and identical across the files of a folder.

  python isra_attribution.py VAL TEST --times origins/test_origins.csv --leads 17-22,25-30,33-38 --out t2m_uk.csv

Calibration: per lead, a + b * (forecast anomaly), least squares on VAL only, applied to TEST.
If Direct.npy is present, Combined = a + b1 * AR + b2 * Direct per lead, also fitted on VAL (no feedback).
MSE gain over AR, percent of AR MSE: calibration (AR - AR_cal) + calibrated skill (AR_cal - X_cal)
+ residual (X_cal - X) = total. --weights w.npy gives node (area) weights.

Intervals (95 %, conditional on the trained models and fitted coefficients):
  with --times FILE.csv (column "origin", ISO times of the test origins, in file order): dependent multiplier bootstrap.
      Gaussian multipliers with covariance max(0, 1 - |time difference| / bandwidth) perturb the per-origin errors, so gaps
      in the calendar are respected. The interval is estimate +- the 95 % quantile of the absolute deviation. --bandwidth 14 (days).
  without --times: moving-block bootstrap (--block in origins; 56 = 14 days of six-hourly starts), percentile interval.
<out>_sensitivity.csv repeats the main quantities with both procedures and with half and double the bandwidth.
<out>_classes.csv names the class of every method by the rules for raw and calibrated gains (D1, D2), one region at a time.

Optional Anchors.npy (same shape; values are read only at the anchor steps given by --anchors) adds the
sparse output combination (only when all --leads lie between two anchors): rollout at the lead plus the two-state windows before and after it. It needs no
direct prediction at the other leads.

A second table, <out>_necessity.csv, gives for each feedback method V, in percent of its calibrated MSE:
  N = 100 * (MSE of the comparator without feedback - calibrated MSE of V) / calibrated MSE of V
      N > 0: feedback better than that comparator; N < 0: the comparator without feedback is better
  reset_loss = share of the calibrated MSE of V removed by adding the rollout (out-of-sample partial r squared)
and, for every method, the ratios a = sd_f / sd_y and b = bias / sd_y with the implied calibration gain.

A third table, <out>_table5.csv, summarises this region: RMSE, ACC, a and N.
Everything printed on the screen is also saved in <out>_log.txt. Send all files.
Needs Python 3.9 or later and NumPy.
"""

import argparse, csv, pathlib, sys
from datetime import datetime
import numpy as np


def leads(s):
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    return np.array(out) - 1


def second_moments(folder, methods, L, w):
    """Per origin and lead: weighted second moments of (1, f1, ..., fk, y), all as anomalies."""
    names = list(methods) + ["obs"]
    arr = [np.load(folder / f"{m}.npy", mmap_mode="r") for m in names]
    C = np.load(folder / "clim.npy", mmap_mode="r")
    for m, x in zip(names, arr):
        if x.shape != C.shape:
            raise SystemExit(f"shape mismatch in {folder}: {m} {x.shape}, clim {C.shape}")
    G = np.empty((C.shape[0], len(L), len(names) + 1, len(names) + 1))
    mae = np.empty((C.shape[0], len(methods)))
    for i in range(C.shape[0]):
        c = np.asarray(C[i][L], float)
        X = np.stack([np.ones_like(c)] + [np.asarray(x[i][L], float) - c for x in arr], 1)
        G[i] = np.einsum("lan,lbn,n->lab", X, X, w)
        mae[i] = [(np.abs(X[:, k + 1] - X[:, -1]) @ w).mean() for k in range(len(methods))]
    if not np.isfinite(G).all():
        raise SystemExit(f"non-finite values in {folder}")
    return G, mae


def coef(G, cols):
    """Least squares y ~ columns, per lead, from summed moments."""
    out = np.zeros((G.shape[0], G.shape[1] - 1))
    for l in range(G.shape[0]):
        A = G[l][np.ix_(cols, cols)]
        out[l, cols] = np.linalg.lstsq(A, G[l][cols, -1], rcond=1e-10)[0]
    return out


def mse(G, B):
    """Per-origin MSE, averaged over leads, of the forecast sum_k B[lead, k] * column k."""
    v = np.concatenate([B, -np.ones((B.shape[0], 1))], 1)
    return np.einsum("la,olab,lb->ol", v, G, v).mean(1)


def moments(S, B):
    """Bias, ratio of standard deviations and correlation, averaged over leads, of the forecast sum_k B[lead, k] * column k."""
    out = []
    for l in range(S.shape[0]):
        g, b = S[l], B[l]
        mf, my = b @ g[:-1, 0], g[0, -1]
        vf = b @ g[:-1, :-1] @ b - mf**2
        vy = g[-1, -1] - my**2
        ok = vf > 1e-12 * vy
        out.append(
            (
                mf - my,
                np.sqrt(max(vf, 0) / vy),
                (b @ g[:-1, -1] - mf * my) / np.sqrt(vf * vy) if ok else np.nan,
            )
        )
    return np.mean(out, 0)


def origin_days(path, n):
    """Origin times in days from the CSV, checked for number and order."""
    with open(path, newline="") as fh:
        t = [datetime.fromisoformat(q["origin"]) for q in csv.DictReader(fh)]
    if len(t) != n:
        raise SystemExit(f"{path} lists {len(t)} origins, but the test files hold {n}")
    d = np.array([(x - t[0]).total_seconds() / 86400 for x in t])
    if (np.diff(d) <= 0).any():
        raise SystemExit(f"the origins in {path} are not in time order")
    return d


def multiplier_weights(days, bandwidth, boot):
    """(boot, n) origin weights 1/n + (xi - mean xi)/n with Gaussian xi and Bartlett covariance in time."""
    n = len(days)
    K = np.maximum(0, 1 - np.abs(days[:, None] - days[None]) / bandwidth)
    ev, V = np.linalg.eigh(K)
    xi = np.random.default_rng(0).standard_normal((boot, n)) @ (V * np.sqrt(np.maximum(ev, 0))).T
    return (1 + xi - xi.mean(1, keepdims=True)) / n


def block_weights(n, bl, boot):
    """(boot, n) origin weights of the moving-block bootstrap."""
    rng = np.random.default_rng(0)
    return (
        np.stack(
            [
                np.bincount(
                    np.concatenate([np.arange(j, j + bl) for j in rng.integers(0, n - bl + 1, n // bl + 1)])[
                        :n
                    ],
                    minlength=n,
                )
                for _ in range(boot)
            ]
        )
        / n
    )


def classify(g, c):
    """Rules D1 and D2, from [estimate, lo, hi] of the raw and of the calibrated reduction."""
    if g[2] < 0:
        return "harmful"
    if g[1] <= 0:
        return "no raw gain detected"
    return (
        "genuine"
        if c[1] > 0
        else (
            "apparent, worse than the calibrated rollout"
            if c[2] < 0
            else "apparent, undetermined after calibration"
        )
    )


class Tee:
    """Write to the screen and to the log file."""

    def __init__(self, path):
        self.screen, self.file = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, t):
        self.screen.write(t)
        self.file.write(t)

    def flush(self):
        self.screen.flush()
        self.file.flush()


def sparse_combination(val, test, L, w, anchors):
    """Per lead: y ~ 1 + rollout + last two states of the previous and of the next anchor window."""

    def rows(folder):
        U, D, Y, C = (np.load(folder / f"{m}.npy", mmap_mode="r") for m in ("AR", "Anchors", "obs", "clim"))
        G = np.empty((U.shape[0], len(L), 7, 7))
        for i in range(U.shape[0]):
            u, dd, y, c = (np.asarray(x[i], float) for x in (U, D, Y, C))
            dd = dd - c
            for k, l in enumerate(L):
                p = max(h for h in anchors if h <= l + 1) - 1
                q = min(h for h in anchors if h > l + 1) - 1
                X = np.stack(
                    [np.ones_like(y[l]), u[l] - c[l], dd[p], dd[p - 1], dd[q], dd[q - 1], y[l] - c[l]]
                )
                G[i, k] = (X * w) @ X.T
        return G

    Gv, Gt = rows(val), rows(test)
    if not (np.isfinite(Gv).all() and np.isfinite(Gt).all()):
        raise SystemExit("non-finite values in the sparse combination")
    B = coef(Gv.mean(0), list(range(6)))
    return mse(Gt, B), moments(Gt.mean(0), B)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("val", type=pathlib.Path)
    p.add_argument("test", type=pathlib.Path)
    p.add_argument("--leads", default="17-22,25-30,33-38")
    p.add_argument("--block", type=int, default=56)
    p.add_argument("--times", type=pathlib.Path)
    p.add_argument("--bandwidth", type=float, default=14.0)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--weights")
    p.add_argument("--anchors", default="8,16,24,32,40")
    p.add_argument("--out", default="attribution.csv")
    a = p.parse_args()
    L = leads(a.leads)
    stem = str(pathlib.Path(a.out).with_suffix(""))
    sys.stdout = Tee(stem + "_log.txt")
    print("isra_attribution.py, version 2, 26 December 2026; arguments:", " ".join(sys.argv[1:]))
    names = {d: sorted(f.name for f in d.glob("*.npy")) for d in (a.val, a.test)}
    if names[a.val] != names[a.test]:
        raise SystemExit(f"the two folders hold different files: {names[a.val]} and {names[a.test]}")
    H = [int(h) for h in a.anchors.split(",")]
    sparse = (a.test / "Anchors.npy").exists() and min(H) <= min(L) + 1 and max(L) + 1 < max(H)
    if (a.test / "Anchors.npy").exists() and not sparse:
        print("Sparse combination skipped: some --leads do not lie between two anchors")
    M = ["AR"] + sorted(
        f.stem for f in a.test.glob("*.npy") if f.stem not in ("obs", "clim", "AR", "Anchors")
    )
    nn = np.load(a.test / "obs.npy", mmap_mode="r").shape[2]
    w = np.load(a.weights).astype(float) if a.weights else np.ones(nn)
    w = w / w.sum()
    Gv, _ = second_moments(a.val, M, L, w)
    Gt, mae = second_moments(a.test, M, L, w)
    Sv, St = Gv.mean(0), Gt.mean(0)
    k = len(M)
    raw, cal, mom, momc = {}, {}, {}, {}
    for j, m in enumerate(M):
        B = np.zeros((len(L), k + 1))
        B[:, j + 1] = 1
        raw[m] = mse(Gt, B)
        mom[m] = moments(St, B)
        C = coef(Sv, [0, j + 1])
        cal[m] = mse(Gt, C)
        momc[m] = moments(St, C)
    if "Direct" in M:
        C = coef(Sv, [0, 1, M.index("Direct") + 1])
        raw["Combined"] = cal["Combined"] = mse(Gt, C)
        mom["Combined"] = moments(St, C)
    if sparse:
        x, mom["Sparse"] = sparse_combination(a.val, a.test, L, w, H)
        raw["Sparse"] = cal["Sparse"] = x
    clim = Gt[:, :, -1, -1].mean(1)
    n = len(clim)
    bl = min(a.block, max(1, n // 4))
    one = np.full(n, 1 / n)
    days = origin_days(a.times, n) if a.times else None
    main_W = multiplier_weights(days, a.bandwidth, a.boot) if a.times else block_weights(n, bl, a.boot)

    def ci(f, W=main_W, sym=bool(a.times)):
        """Estimate and 95 % interval of a statistic f that takes origin weights."""
        est = float(f(one[None])[0])
        v = f(W)
        if sym:
            q = np.quantile(np.abs(v - est), 0.95)
            return [est, est - q, est + q]
        return [est, *np.percentile(v, [2.5, 97.5])]

    skill = lambda x, z: lambda W: 100 * (1 - np.sqrt((W @ x) / (W @ z)))
    ratio = lambda x, z: lambda W: 100 * ((W @ x) / (W @ z) - 1)
    print(
        f"intervals: "
        + (
            f"dependent multiplier, bandwidth {a.bandwidth:g} days"
            if a.times
            else f"moving blocks of {bl} origins"
        )
    )
    head = [
        "method",
        "rmse",
        "rmse_cal",
        "mae",
        "bias",
        "activity_ratio",
        "acc",
        "skill_vs_AR",
        "lo",
        "hi",
        "cal_skill_vs_cal_AR",
        "lo",
        "hi",
        "skill_vs_clim",
        "lo",
        "hi",
        "calibration_pct",
        "calibrated_skill_pct",
        "residual_pct",
        "total_pct",
    ]
    A, Ac = raw["AR"].mean(), cal["AR"].mean()
    with open(a.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(head)
        for m in raw:
            x, xc = raw[m], cal[m]
            d = [mae[:, M.index(m)].mean() if m in M else np.nan, *mom[m]]
            row = [
                np.sqrt(x.mean()),
                np.sqrt(xc.mean()),
                *d,
                *ci(skill(x, raw["AR"])),
                *ci(skill(xc, cal["AR"])),
                *ci(skill(x, clim)),
                100 * (A - Ac) / A,
                100 * (Ac - xc.mean()) / A,
                100 * (xc.mean() - x.mean()) / A,
                100 * (A - x.mean()) / A,
            ]
            wr.writerow([m] + ["" if np.isnan(q) else f"{q:.4f}" for q in row])
            print(f"{m:10s}", " ".join(f"{h}={q:.3f}" for h, q in zip(head[1:], row)))
        wr.writerow(["Climatology", f"{np.sqrt(clim.mean()):.4f}"] + [""] * (len(head) - 2))
    out2 = stem + "_necessity.csv"
    NEC = {}
    stats = {}
    with open(out2, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["method", "a", "b", "implied_calibration_gain", "comparator", "N", "lo", "hi"])
        for j, m in enumerate(M, 1):
            vy = St[:, -1, -1] - St[:, 0, -1] ** 2
            sa = np.sqrt(np.maximum(St[:, j, j] - St[:, 0, j] ** 2, 0) / vy)
            sb = (St[:, 0, j] - St[:, 0, -1]) / np.sqrt(vy)
            sr = np.where(
                sa > 1e-9, (St[:, j, -1] - St[:, 0, j] * St[:, 0, -1]) / np.maximum(sa * vy, 1e-12), 0
            )
            gain = 100 * (
                1 - np.sqrt((vy * (1 - sr**2)).mean() / (vy * (sb**2 + sa**2 + 1 - 2 * sa * sr)).mean())
            )
            info = [f"{sa.mean():.4f}", f"{sb.mean():.4f}", f"{gain:.4f}"]
            if m in ("AR", "Direct", "Pers"):
                wr.writerow([m, *info, "", "", "", ""])
                print(f"{m}: a={info[0]} b={info[1]} implied gain={info[2]}")
                continue
            fn = {c: ratio(cal[c], cal[m]) for c in ("AR", "Direct", "Combined", "Sparse") if c in cal}
            both = mse(Gt, coef(Sv, [0, 1, j]))
            fn["reset_loss"] = lambda W, b=both, c=cal[m]: 100 * (1 - (W @ b) / (W @ c))
            res = {c: ci(f) for c, f in fn.items()}
            stats[m] = {
                "g": skill(raw[m], raw["AR"]),
                "g_cal": skill(cal[m], cal["AR"]),
                **{f"N vs {c}" if c != "reset_loss" else c: f for c, f in fn.items()},
            }
            NEC[m] = res
            for c, v in res.items():
                wr.writerow([m, *info, c, *[f"{x:.4f}" for x in v]])
            print(
                f"{m}: a={info[0]} b={info[1]} implied gain={info[2]} |",
                "; ".join(f"{c} {v[0]:.1f} ({v[1]:.1f}, {v[2]:.1f})" for c, v in res.items()),
            )
    with open(stem + "_classes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["method", "g", "lo", "hi", "g_cal", "lo", "hi", "class"])
        print("\nClasses:")
        for m, f in stats.items():
            u, v = ci(f["g"]), ci(f["g_cal"])
            k = classify(u, v)
            wr.writerow([m, *[f"{q:.2f}" for q in u + v], k])
            print(
                f"  {m}: raw {u[0]:.2f} ({u[1]:.2f}, {u[2]:.2f}), calibrated {v[0]:.2f} ({v[1]:.2f}, {v[2]:.2f}): {k}"
            )
    P = [
        (f"moving blocks, {b} origins", block_weights(n, b, a.boot), False)
        for b in sorted({max(1, bl // 2), bl, min(2 * bl, max(1, n // 4))})
    ]
    if a.times:
        P = [
            (f"multiplier, {b:g} days", multiplier_weights(days, b, a.boot), True)
            for b in (a.bandwidth / 2, a.bandwidth, 2 * a.bandwidth)
        ] + P
    with open(stem + "_sensitivity.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["method", "quantity", "procedure", "estimate", "lo", "hi"])
        wr.writerows(
            [m, q, name, *[f"{x:.3f}" for x in ci(f, W, sym)]]
            for m, d in stats.items()
            for q, f in d.items()
            for name, W, sym in P
        )
    T = [
        ("Climatology", clim, None, ""),
        ("Persistence", raw.get("Pers"), mom.get("Pers"), ""),
        ("Rollout", raw["AR"], mom["AR"], ""),
        ("Rollout, calibrated (C1)", cal["AR"], momc["AR"], "AR"),
        ("ISRA", raw.get("ISRA"), mom.get("ISRA"), ""),
        ("ISRA, calibrated", cal.get("ISRA"), momc.get("ISRA"), "0"),
        ("Sparse combination (C3)", raw.get("Sparse"), mom.get("Sparse"), "Sparse"),
        ("Shuffled anchor (C4)", raw.get("NullShuf"), mom.get("NullShuf"), ""),
        ("Climatological anchor (C4)", raw.get("NullClim"), mom.get("NullClim"), ""),
    ]
    with open(stem + "_table5.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["forecast", "RMSE", "ACC", "a", "N_FB", "N_FB_lo", "N_FB_hi"])
        print("\nTable 5:")
        for name, x, d, c in T:
            if x is None:
                print(f"  {name}: file not supplied")
                continue
            nec = (
                [f"{q:.2f}" for q in NEC["ISRA"][c]]
                if c in ("AR", "Sparse") and c in NEC.get("ISRA", {})
                else ["0", "", ""] if c == "0" else ["", "", ""]
            )
            row = (
                [name, f"{np.sqrt(x.mean()):.4f}"]
                + (["", ""] if d is None else ["" if np.isnan(d[2]) else f"{d[2]:.4f}", f"{d[1]:.4f}"])
                + nec
            )
            wr.writerow(row)
            print("  " + " | ".join(q or "-" for q in row))
    print(
        f"climatology rmse={np.sqrt(clim.mean()):.4f}; origins={n}; written {a.out} and {stem}_necessity, _classes, _sensitivity, _table5 (.csv) and _log.txt"
    )


if __name__ == "__main__":
    main()
