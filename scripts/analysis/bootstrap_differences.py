"""Paired temporal moving-block intervals from per-initialisation sufficient statistics."""

from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from evidence_math import moving_block_indices, pooled_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--block-days", type=int, nargs="+", default=[14, 7, 28])
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--season-stratification", choices=["quarter", "none"], default="quarter")
    args = parser.parse_args()
    if args.replicates < 100 or any(x < 1 for x in args.block_days):
        parser.error("Use at least 100 replicates and positive block lengths")
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    if manifest["status"] != "COMPLETE" or manifest["test_scope"] != "full_test":
        parser.error("Intervals require a complete full-test run, not a smoke/partial run")
    expected_digest = manifest.get("cohort_statistics_sha256")
    if (
        expected_digest
        and hashlib.sha256((args.run_dir / "per_initialisation.csv.gz").read_bytes()).hexdigest()
        != expected_digest
    ):
        raise ValueError("Per-initialisation statistics no longer match the recorded completed run")
    groups = defaultdict(dict)
    with gzip.open(args.run_dir / "per_initialisation.csv.gz", "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["space"], row["variable"], row["lead_set"], row["method"])
            origin = int(row["init_unix"])
            if origin in groups[key]:
                raise ValueError(f"Duplicate forecast origin: {key}/{origin}")
            groups[key][origin] = (float(row["abs_sum"]), float(row["sq_sum"]), int(row["N"]))
    pairs = manifest["bootstrap_comparisons"]
    results = []
    problems = []
    index_cache = {}
    bootstrap_cache = {}
    group_keys = sorted({key[:3] for key in groups})
    for group_index, (space, variable, lead_set) in enumerate(group_keys):
        print(f"Bootstrap {group_index+1}/{len(group_keys)}: {variable}, {lead_set}", flush=True)
        for method, reference in pairs:
            a = groups.get((space, variable, lead_set, method))
            b = groups.get((space, variable, lead_set, reference))
            if a is None or b is None:
                continue  # A1 has only the ten-anchor support.
            if set(a) != set(b):
                raise ValueError(f"Paired origins differ: {method}/{reference}")
            origins = np.asarray(sorted(a), dtype=np.int64)
            left = np.asarray([a[t] for t in origins])
            right = np.asarray([b[t] for t in origins])
            if not np.array_equal(left[:, 2], right[:, 2]):
                raise ValueError("Paired verification counts differ")
            point_a = pooled_error(*left.T)
            point_b = pooled_error(*right.T)
            for days in args.block_days:
                cache_key = (tuple(origins), days)
                try:
                    strata = (
                        [(datetime.fromtimestamp(t, timezone.utc).month - 1) // 3 for t in origins]
                        if args.season_stratification == "quarter"
                        else None
                    )
                    if cache_key not in index_cache:
                        index_cache[cache_key] = moving_block_indices(
                            origins, days * 4, args.replicates, args.seed + days, strata=strata
                        )
                    indices = index_cache[cache_key]
                except ValueError as error:
                    problems.append(
                        dict(
                            space=space,
                            variable=variable,
                            lead_set=lead_set,
                            block_days=days,
                            reason=str(error),
                        )
                    )
                    continue

                # Pool each resampled set before square roots/ratios. Chunked arrays
                # keep memory bounded and use identical indices for both methods.
                def resampled_errors(label, values):
                    cache_key = (space, variable, lead_set, label, days)
                    if cache_key not in bootstrap_cache:
                        pieces = []
                        for start in range(0, args.replicates, 100):
                            take = indices[start : start + 100]
                            pieces.append(
                                np.stack(
                                    pooled_error(values[take, 0], values[take, 1], values[take, 2]), axis=1
                                )
                            )
                        bootstrap_cache[cache_key] = np.concatenate(pieces)
                    return bootstrap_cache[cache_key]

                ea = resampled_errors(method, left)
                eb = resampled_errors(reference, right)
                for metric_index, metric in enumerate(("MAE", "RMSE")):
                    difference = ea[:, metric_index] - eb[:, metric_index]
                    lo, hi = np.quantile(difference, [0.025, 0.975])
                    defined = point_b[metric_index] != 0 and not np.any(eb[:, metric_index] == 0)
                    if defined:
                        skill = 100 * (1 - ea[:, metric_index] / eb[:, metric_index])
                        sl, sh = np.quantile(skill, [0.025, 0.975])
                    else:
                        sl = sh = None
                    results.append(
                        dict(
                            experiment=manifest["experiment"],
                            space=space,
                            variable=variable,
                            lead_set=lead_set,
                            method=method,
                            reference=reference,
                            metric=metric,
                            origins=len(origins),
                            block_days=days,
                            replicates=args.replicates,
                            difference_method_minus_reference=point_a[metric_index] - point_b[metric_index],
                            error_method=point_a[metric_index],
                            error_reference=point_b[metric_index],
                            difference_ci_low=lo,
                            difference_ci_high=hi,
                            skill_pct=(
                                100 * (1 - point_a[metric_index] / point_b[metric_index]) if defined else None
                            ),
                            skill_ci_low_pct=sl,
                            skill_ci_high_pct=sh,
                            interval="paired pointwise percentile 95%",
                            skill_status="defined" if defined else "unavailable_zero_reference",
                            training_seed_uncertainty_included=False,
                            validation_fit_uncertainty_included=False,
                        )
                    )
    interval_file = args.run_dir / "paired_block_intervals.csv"
    if results:
        with interval_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    elif interval_file.exists():
        interval_file.unlink()
    record = dict(
        status=(
            "UNAVAILABLE"
            if not results
            else "PARTIAL" if problems or 14 not in args.block_days else "COMPLETE"
        ),
        primary_block_days=14 if 14 in args.block_days else None,
        block_days=args.block_days,
        seed=args.seed,
        season_stratification=args.season_stratification,
        replicates=args.replicates,
        interval_rows=len(results),
        excluded_short_segments=problems,
        interpretation="Conditional on selected checkpoints, fitted alpha and the 2024 origin population. "
        + (
            "Quarter-stratified blocks preserve seasonal origin counts. "
            if args.season_stratification == "quarter"
            else "No seasonal stratification requested. "
        )
        + "No multiplicity correction. Block-length sensitivity must be retained.",
        references=[
            "https://doi.org/10.1214/aos/1176347265",
            "https://doi.org/10.1080/01621459.1994.10476870",
        ],
    )
    (args.run_dir / "bootstrap_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "excluded_short_segments"}, indent=2))


if __name__ == "__main__":
    main()
