"""Run the unmodified v2 analysis in separate processes. Keep all outputs by region and horizon set."""

import csv, subprocess, sys, time
from .validate_isra_exports import BASE, TOL, CHANNELS, log, save, need, np, json

LEADS = {"18": "17-22,25-30,33-38", "24": "9-14,17-22,25-30,33-38", "40": "1-40"}


def calibration_audit(data, dest, key):
    """Retain validation fits and paired test errors. No estimation on test origins."""
    from . import isra_attribution as v2

    names = ["AR"] + sorted(
        f.stem for f in (data / "test").glob("*.npy") if f.stem not in ("obs", "clim", "AR", "Anchors")
    )
    n = np.load(data / "test/obs.npy", mmap_mode="r").shape[2]
    w = np.ones(n) / n
    L = np.arange(40)
    G, _ = v2.second_moments(data / "val", names, L, w)
    S = G.mean(0)
    del G
    G, _ = v2.second_moments(data / "test", names, L, w)
    columns = ["intercept", *names]
    audit = dict(columns=np.array(columns), lead=L + 1)
    for j, name in enumerate(names, 1):
        coeff = v2.coef(S, [0, j])
        audit[name + "_coefficients"] = coeff
        # Per-origin and per-lead MSE. These also permit independent interval checks.
        audit[name + "_raw_mse"] = G[:, :, j, j] - 2 * G[:, :, j, -1] + G[:, :, -1, -1]
        v = np.c_[coeff, -np.ones(len(L))]
        audit[name + "_cal_mse"] = np.einsum("la,olab,lb->ol", v, G, v)
    for count, leads in LEADS.items():
        l = v2.leads(leads)
        raw = audit["AR_raw_mse"][:, l].mean()
        cal = audit["AR_cal_mse"][:, l].mean()
        audit["heldout_C1_gain_pct_" + count] = 100 * (1 - np.sqrt(cal / raw))
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f"{key}_calibration.npz", **audit)


def run(script, *args):
    cmd = [sys.executable, "-u", str(BASE / script), *map(str, args)]
    log("RUN", *cmd)
    subprocess.run(cmd, check=True, stderr=subprocess.STDOUT)


def check(folder, r, pilot):
    top = folder / "pilot" if pilot else folder
    dest = top / "checks"
    dest.mkdir(parents=True, exist_ok=True)
    for var in ["t2m"] if pilot else CHANNELS:
        dataset = top / f"{var}_{r}"
        run(
            "check_isra_files.py",
            dataset / "val",
            dataset / "test",
            "--tol",
            TOL[var],
            "--out",
            dest / f"check_{var}_{r}.csv",
        )


def analyse(folder, r, var, lead, boot=2000):
    dest = folder / "results" / lead
    dest.mkdir(parents=True, exist_ok=True)
    key = f"{var}_{r}"
    data = folder / key
    start = time.monotonic()
    if lead == "18":
        log(key, "saving validation calibration coefficients and paired test MSE")
        calibration_audit(data, folder / "audit", key)
    run(
        "isra_attribution.py",
        data / "val",
        data / "test",
        "--times",
        folder / "origins/test_origins.csv",
        "--leads",
        LEADS[lead],
        "--block",
        56,
        "--bandwidth",
        14,
        "--boot",
        boot,
        "--out",
        dest / f"{key}.csv",
    )

    def read(suffix):
        with (dest / f"{key}{suffix}.csv").open(newline="") as f:
            return list(csv.reader(f))[1:]

    raw = read("")
    methods = {row[0]: row for row in raw}
    for name, row in methods.items():
        if name == "Climatology":
            continue
        need(
            np.isfinite([float(row[i]) for i in (1, 2, 7, 8, 9, 10, 11, 12)]).all(),
            f"Undefined interval: {key} {lead} {name}",
        )
        need(abs(sum(map(float, row[-4:-1])) - float(row[-1])) < 0.001, "MSE decomposition mismatch")
    classes = read("_classes")
    comparisons = read("_necessity")
    table = read("_table5")
    sensitivity = read("_sensitivity")
    need(any(t[0] == "Sparse" for t in raw) == (lead != "40"), "Unexpected Sparse support")
    need({"AR", "Pers", "ISRA", "A2", "A3", "A4", "NullShuf"} <= methods.keys(), "Missing methods")
    need(len(table) >= 7 and len(classes) >= 5 and len(sensitivity) > 0, "Incomplete attribution outputs")
    for row in sensitivity:
        need(np.isfinite([float(t) for t in row[-3:]]).all(), f"Undefined sensitivity interval: {row}")
    from . import isra_attribution as v2

    with np.load(folder / "audit" / f"{key}_calibration.npz") as audit:
        heldout = float(audit["heldout_C1_gain_pct_" + lead])
        L = v2.leads(LEADS[lead])
        for name in audit["columns"][1:]:
            for i, kind in [(1, "raw"), (2, "cal")]:
                value = np.sqrt(audit[name + "_" + kind + "_mse"][:, L].mean())
                need(abs(float(methods[name][i]) - value) < 0.000051, f"Inconsistent {name} {kind} RMSE")
    summary = dict(
        region=r,
        variable=var,
        steps=lead,
        seconds=time.monotonic() - start,
        calibration_gain_pct_heldout=heldout,
        calibration_gain_implied_pct=float(next(row[3] for row in comparisons if row[0] == "AR")),
        primary="Bartlett dependent multiplier 14 days",
        bootstrap_replicates=boot,
        classes={row[0]: row[-1] for row in classes},
        ISRA_N={row[4]: [float(x) for x in row[5:]] for row in comparisons if row[0] == "ISRA"},
    )
    save(dest / f"{key}_summary.json", summary)
    log("DONE", key, lead, summary["classes"]["ISRA"])
    return summary
