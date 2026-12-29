"""Check the files for isra_attribution.py and print the first results.

  python check_isra_files.py VAL TEST --out check_t2m_uk.csv

1. Same file names, shapes and finite values in both folders (Anchors.npy: anchor steps only).
2. Raw RMSE reduction of ISRA against AR on the test origins: 40 steps, 10 anchor steps, 18 non-anchor steps.
3. Rollout statistics per step on the test origins, as anomalies from clim.npy:
   a = sd_f / sd_y, b = bias / sd_y, r = correlation, G = 1 - sqrt((1 - r^2) / (b^2 + a^2 + 1 - 2 a r)).
4. Consistency: AR and ISRA must agree before the first anchor (steps 1-6), and ISRA must equal Anchors.npy at the ten
   anchor steps. Policies A2 (matched), A3 and A4 must equal AR on steps 1-14. A difference points to a shift by one step, wrong units, other nodes or another blending policy.
Run it first on about 10 origins, then on the full set. Everything printed is also saved in <out>_log.txt.
Needs Python 3.9 or later and NumPy.
"""

import argparse, csv, pathlib, sys
import numpy as np

NON = [s for a, b in ((17, 22), (25, 30), (33, 38)) for s in range(a, b + 1)]
ANC = [s for h in (8, 16, 24, 32, 40) for s in (h - 1, h)]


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


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("val", type=pathlib.Path)
p.add_argument("test", type=pathlib.Path)
p.add_argument("--out", default="check.csv")
p.add_argument(
    "--tol",
    type=float,
    default=0.02,
    help="largest accepted mean absolute difference in check 4, in the units of the variable",
)
a = p.parse_args()
bad = []
sys.stdout = Tee(str(pathlib.Path(a.out).with_suffix("")) + "_log.txt")
print("check_isra_files.py, version 2, 26 December 2026; arguments:", " ".join(sys.argv[1:]))
names = {d: sorted(f.stem for f in d.glob("*.npy")) for d in (a.val, a.test)}
if names[a.val] != names[a.test]:
    bad.append(f"different files: {names[a.val]} and {names[a.test]}")
for need in ("obs", "clim", "AR", "ISRA"):
    if need not in names[a.test]:
        raise SystemExit(f"missing {need}.npy in {a.test}")
for d in (a.val, a.test):
    ref = np.load(d / "obs.npy", mmap_mode="r").shape
    print(d, "origins, steps, nodes =", ref)
    if len(ref) != 3 or ref[1] != 40:
        raise SystemExit("expected shape (origin, 40, node)")
    for n in names[d]:
        x = np.load(d / f"{n}.npy", mmap_mode="r")
        if x.shape != ref:
            bad.append(f"{d}/{n}: shape {x.shape}")
            continue
        steps = [s - 1 for s in ANC] if n == "Anchors" else list(range(40))
        if not all(np.isfinite(x[i][steps]).all() for i in range(ref[0])):
            bad.append(f"{d}/{n}: non-finite values")


def stop(lines):
    text = "PROBLEMS:\n" + "\n".join(lines)
    print(text)
    sys.stdout.flush()
    sys.exit(1)


if bad:
    stop(bad)
for d in (a.val, a.test):  # check 4, on up to 50 origins spread over the folder
    X = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in names[d]}
    pick = np.unique(np.linspace(0, len(X["obs"]) - 1, 50).astype(int))
    gap = lambda m, n, st: float(
        np.mean(
            [np.abs(np.asarray(X[m][i], float)[st] - np.asarray(X[n][i], float)[st]).mean() for i in pick]
        )
    )
    first = list(range(6))
    anc = [s - 1 for s in ANC]
    todo = [(m, "AR", first, "steps 1-6") for m in ("ISRA", "NullShuf", "NullClim") if m in X] + (
        [("ISRA", "Anchors", anc, "anchor steps")] if "Anchors" in X else []
    )
    todo += [
        (m, "AR", list(range(14)), "steps 1-14") for m in X if m.startswith(("A2", "A3", "A4"))
    ]  # limit 0 at the first anchor
    for m, n, st, what in todo:
        g = gap(m, n, st)
        print(f"{d}: mean absolute difference {m} - {n}, {what}: {g:.5f}")
        if g > a.tol:
            bad.append(f"{d}: {m} and {n} should agree at the {what}, but differ by {g:.4f} on average")
    if "NullShuf" in X and gap("NullShuf", "ISRA", anc) <= a.tol:
        bad.append(f"{d}: NullShuf equals ISRA at the anchor steps, so the anchors were not exchanged")
    m = float(np.mean([np.asarray(X["obs"][i], float).mean() for i in pick]))
    print(f"{d}: mean of obs = {m:.2f} (2 m temperature in K: about 270 to 300)")

O, C, U, I = (np.load(a.test / f"{n}.npy", mmap_mode="r") for n in ("obs", "clim", "AR", "ISRA"))
S = np.zeros((40, 7))  # sums per step: f, y, ff, yy, fy, and squared errors of AR and ISRA
for i in range(O.shape[0]):
    o, c, u, v = (np.asarray(x[i], float) for x in (O, C, U, I))
    f, y = u - c, o - c
    S += np.stack(
        [
            f.mean(1),
            y.mean(1),
            (f * f).mean(1),
            (y * y).mean(1),
            (f * y).mean(1),
            ((u - o) ** 2).mean(1),
            ((v - o) ** 2).mean(1),
        ],
        1,
    )
S /= O.shape[0]
mf, my, ff, yy, fy, eu, ev = S.T
for label, L in (("all 40 steps", range(1, 41)), ("10 anchor steps", ANC), ("18 non-anchor steps", NON)):
    j = [s - 1 for s in L]
    ru, rv = np.sqrt(eu[j].mean()), np.sqrt(ev[j].mean())
    print(f"{label}: rollout {ru:.4f}, ISRA {rv:.4f}, reduction {100 * (1 - rv / ru):.2f}%")
vy = yy - my**2
sy = np.sqrt(vy)
sf = np.sqrt(ff - mf**2)
A, B = sf / sy, (mf - my) / sy
r = (fy - mf * my) / (sf * sy)
G = 100 * (1 - np.sqrt((1 - r**2) / (B**2 + A**2 + 1 - 2 * A * r)))
with open(a.out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["step", "a", "b", "r", "calibration_gain_pct", "rmse_AR", "rmse_ISRA"])
    for k in range(40):
        w.writerow([k + 1] + [f"{q:.4f}" for q in (A[k], B[k], r[k], G[k], np.sqrt(eu[k]), np.sqrt(ev[k]))])
j = [s - 1 for s in NON]
gn = 100 * (1 - np.sqrt((vy[j] * (1 - r[j] ** 2)).mean() / eu[j].mean()))
print(
    f"rollout, mean of 18 non-anchor steps: a={A[j].mean():.3f} b={B[j].mean():.3f} r={r[j].mean():.3f}; calibration alone can give {gn:.2f}% (pooled)"
)
cl = np.sqrt(
    np.mean(
        [((np.asarray(O[i], float) - np.asarray(C[i], float)) ** 2).mean(1) for i in range(O.shape[0])], 0
    )
)
print(
    f"RMSE at step 1: rollout {np.sqrt(eu[0]):.4f}, climatology {cl[0]:.4f}"
    + (
        ""
        if np.sqrt(eu[0]) < cl[0]
        else "  <-- the rollout should be much better here: check the time alignment"
    )
)
if bad:
    stop(bad + ["The numbers above are not reliable until this is solved."])
print("files are consistent; written", a.out)
