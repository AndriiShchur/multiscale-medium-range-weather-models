"""Paired comparisons on saved per-origin losses, without loading a G3 model."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import io
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from meteomesh.attribution.isra_attribution import multiplier_weights

LEADS = {
    "18": [i for i in range(16, 40) if i % 8 < 6],
    "24": [i for i in range(8, 40) if i % 8 < 6],
    "40": list(range(40)),
    "anchors": [i for i in range(40) if i % 8 >= 6],
    "9-14": list(range(8, 14)),
}
PAIRS = [
    ("AR_cal", "AR_raw"),
    ("ISRA_raw", "AR_raw"),
    ("ISRA_cal", "AR_cal"),
    ("ISRA_raw", "Pers_raw"),
    ("Pers_cal", "ISRA_cal"),
    ("A3_cal", "A2_cal"),
    ("A4_cal", "A2_cal"),
    ("A4_cal", "A3_cal"),
    ("A3_cal", "ISRA_cal"),
    ("A4_cal", "ISRA_cal"),
    ("ISRA_raw", "NullShuf_raw"),
    ("ISRA_cal", "NullShuf_cal"),
    ("ISRA_raw", "NullClim_raw"),
    ("ISRA_cal", "NullClim_cal"),
]


def contrasts(data, weights, region, variable):
    arrays = {name[:-4]: data[name] for name in data.files if name.endswith("_mse")}
    if any(x.shape != (weights.shape[1], 40) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError(f"Incompatible per-origin loss arrays for {region}/{variable}")
    for window, indices in LEADS.items():
        losses = {k: v[:, indices].mean(axis=1) for k, v in arrays.items()}
        means = {k: v.mean() for k, v in losses.items()}
        estimates = {k: weights @ v for k, v in losses.items()}
        for method, ref in PAIRS:
            if ref.startswith("NullClim") and ref not in losses:
                continue
            if means[ref] <= 0 or (estimates[ref] <= 0).any() or (estimates[method] < 0).any():
                raise ValueError(f"Invalid RMSE ratio for {region}/{variable}/{window}/{method}/{ref}")
            gain = 100 * (1 - np.sqrt(means[method] / means[ref]))
            boot = 100 * (1 - np.sqrt(estimates[method] / estimates[ref]))
            radius = np.quantile(abs(boot - gain), 0.95)
            yield dict(
                region=region,
                variable=variable,
                window=window,
                method=method,
                reference=ref,
                gain_pct=gain,
                lo=gain - radius,
                hi=gain + radius,
                sum_lead_mse_reduction=(means[ref] - means[method]) * len(indices),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="reports.zip or ISRA output directory")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/analysis/paired_comparisons.csv")
    parser.add_argument("--region", choices=("uk", "ukr", "both"), default="both")
    args = parser.parse_args()
    archive = zipfile.ZipFile(args.source) if args.source.is_file() else None

    def read(name):
        return archive.read(name) if archive else (args.source / name).read_bytes()

    results = []
    try:
        cohort = csv.DictReader(io.StringIO(read("origins/test_origins.csv").decode("utf-8-sig")))
        times = [datetime.fromisoformat(row["origin"]) for row in cohort]
        days = np.array([(t - times[0]).total_seconds() / 86400 for t in times])
        if len(days) != 1412 or (np.diff(days) <= 0).any():
            raise ValueError("Expected 1,412 ordered test starts.")
        weights = multiplier_weights(days, 14, 2000)
        for region in ("uk", "ukr") if args.region == "both" else (args.region,):
            for var in ("t2m", "u10", "v10", "tp"):
                print(region, var, flush=True)
                with np.load(io.BytesIO(read(f"audit/{var}_{region}_calibration.npz"))) as audit:
                    results.extend(contrasts(audit, weights, region, var))
    finally:
        if archive:
            archive.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(args.out)


if __name__ == "__main__":
    main()
