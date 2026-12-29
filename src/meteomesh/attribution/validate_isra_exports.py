"""Calendar, donor, units, model and verification checks independent of the attribution script."""

from pathlib import Path
from datetime import datetime, timedelta, timezone
import csv, hashlib, json, os, time
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
REFERENCE = ROOT / "configs/analysis/isra_reference.json"
NODES = {"uk": 1412, "ukr": 1023}
CHANNELS = {"t2m": "t2m@sfc", "u10": "u10@sfc", "v10": "v10@sfc", "tp": "tp_raw"}
METHODS = {"AR": "AR", "ISRA": "alpha1_all", "A2": "A2-granular-matched", "A3": "A3", "A4": "A4"}
ANC = np.array([j for i in range(8, 41, 8) for j in (i - 2, i - 1)])
SETS = {
    "full_rollout": np.arange(40),
    "anchor_windows": ANC,
    "matched_propagated_non_anchor_steps": np.array([i for i in range(16, 40) if i % 8 < 6]),
    "propagated_non_anchor_steps": np.array([i for i in range(8, 40) if i % 8 < 6]),
}
TOL = {"t2m": 0.02, "u10": 0.02, "v10": 0.02, "tp": 0.002}  # K, m/s, m/s, mm
SPLITS = ("val", "test")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n", encoding="utf8")
    os.replace(tmp, path)


def log(*args):
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "UTC |", *args, flush=True)


def read_dates(folder, split):
    from .make_origins import origins

    def read(key):
        with (folder / f"{split}_{key}.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    rows, pairs = read("origins"), read("donors")
    times = [datetime.fromisoformat(x["origin"]) for x in rows]
    expected = origins(2014, 2023, 29) if split == "val" else origins(2024, 2024)
    need(times == expected and len(times) == (500 if split == "val" else 1412), f"Incorrect {split} cohort")
    donors = [int(x["donor_index"]) for x in pairs]
    need(sorted(donors) == list(range(len(times))), f"Invalid donor permutation {split}")
    for i, (a, b) in enumerate(zip(rows, pairs)):
        j = donors[i]
        t, u = times[i], times[j]
        need(
            int(a["index"]) == i == int(b["index"])
            and b["origin"] == a["origin"]
            and b["donor_origin"] == rows[j]["origin"]
            and (t.month, t.hour) == (u.month, u.hour)
            and abs(t - u) >= timedelta(days=10),
            f"Donor mismatch {split} row {i}",
        )
        need(
            t + timedelta(days=10) < datetime(2024 if split == "val" else 2025, 1, 1),
            "Forecast outside split",
        )
    return times, donors


def files(null_clim):
    return ["obs", "clim", "AR", "ISRA", "Anchors", "Pers", "NullShuf", "A2", "A3", "A4"] + (
        ["NullClim"] if null_clim else []
    )


def verify(folder, reg, var, split, donors, reference, null_clim, pilot=False):
    expected = files(null_clim)
    n = 10 if pilot else len(donors)
    need(
        set(p.stem for p in folder.glob("*.npy")) == set(expected),
        f"Unexpected or missing arrays in {folder}",
    )
    arrays = {m: np.load(folder / (m + ".npy"), mmap_mode="r") for m in expected}
    for m, x in arrays.items():
        need(x.shape == (n, 40, NODES[reg]) and x.dtype == np.float32, f"Bad {m} layout {x.shape} {x.dtype}")
    non = np.setdiff1d(np.arange(40), ANC)
    sums = {m: np.zeros(40) for m in METHODS}
    gaps = {"ISRA": 0.0, "NullShuf": 0.0}
    for i in range(n):
        data = {m: x[i] for m, x in arrays.items()}
        for m, x in data.items():
            if m == "Anchors":
                need(np.isnan(x[non]).all() and np.isfinite(x[ANC]).all(), f"Wrong anchor mask {i}")
            else:
                need(np.isfinite(x).all(), f"Non-finite {folder}/{m} row {i}")
        for m in ["ISRA", "NullShuf"] + (["NullClim"] if null_clim else []):
            need(
                np.allclose(data[m][:6], data["AR"][:6], rtol=0, atol=1e-6), f"Changed initial steps {m}/{i}"
            )
        for m, j in [("ISRA", i), ("NullShuf", donors[i])]:
            if pilot and m == "NullShuf":
                continue  # direct donor checked during the forward pass
            gaps[m] = max(gaps[m], float(np.abs(data[m][ANC] - arrays["Anchors"][j, ANC]).mean()))
        if var == "t2m":
            need(
                210 < float(data["obs"].mean()) < 335 and 210 < float(data["clim"].mean()) < 335,
                "Expected Kelvin",
            )
        for m in METHODS:
            sums[m] += np.square(data[m].astype(float) - data["obs"]).mean(axis=-1)
    need(max(gaps.values()) <= TOL[var], f"{folder} wrong donor/anchor or units {gaps}")
    report = {"origins": n, "max_anchor_mae": gaps, "rmse": {}, "reduction_pct": {}}
    errors = []
    for name, L in SETS.items():
        rmse = {m: float(np.sqrt(s[L].mean() / n)) for m, s in sums.items()}
        report["rmse"][name] = rmse
        red = 100 * (1 - rmse["ISRA"] / rmse["AR"])
        report["reduction_pct"][name] = red
        if split == "test" and not pilot:
            for m, old in METHODS.items():
                key = f"{CHANNELS[var]}:{old}:{name}"
                if key not in reference and not (var == "t2m" and m in ("AR", "ISRA")):
                    continue
                ref = reference[key] * (1000 if var == "tp" else 1)
                if abs(rmse[m] / ref - 1) > 0.002:
                    errors.append(f"{key}: RMSE {rmse[m]} vs {ref}")
            if var == "t2m":
                truth = 100 * (1 - reference[f"t2m@sfc:alpha1_all:{name}"] / reference[f"t2m@sfc:AR:{name}"])
                if abs(red - truth) > 0.05:
                    errors.append(f"{name}: {red} vs {truth} (pp)")
    report["errors"] = errors
    save(folder / "verification.json", report)
    log(reg, var, split, "ISRA vs AR (%):", {k: round(x, 4) for k, x in report["reduction_pct"].items()})
    need(not errors, "Historical reproduction failed. Review verification.json: " + " | ".join(errors))
    return report
