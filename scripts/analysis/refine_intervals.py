"""Recompute paired inference locally; preserve all returned Vast artefacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from dependent_multiplier import paired_scores, standard_errors, temporal_kernel

HERE = Path(__file__).resolve().parent
VARIANTS = [
    ("quadratic_spectral", 14),
    ("quadratic_spectral", 7),
    ("quadratic_spectral", 28),
    ("bartlett", 14),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def direction(lo, hi):
    return "lower_error" if lo > 0 else "higher_error" if hi < 0 else "unresolved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uk", type=Path, required=True, help="Controls run containing uk/ and analysis/")
    parser.add_argument("--ukr", type=Path, required=True, help="Controls run containing ukr/ and analysis/")
    parser.add_argument("--out", type=Path, default=HERE.parents[1] / "outputs/intervals")
    args = parser.parse_args()
    RUNS = {"UK": args.uk.resolve(), "UKR": args.ukr.resolve()}
    OUT = args.out.resolve()
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    validation = json.loads((OUT / "synthetic_validation.json").read_text())
    assert validation["status"] == "IMPLEMENTATION_CHECKS_PASS"
    calibration = pd.read_csv(OUT / "reference_calibration.csv").set_index(["kernel", "bandwidth_days"])
    results = []
    sources = {}
    cohorts = {}
    kernel_cache = {}
    old = []
    pooled = []
    for experiment, run in RUNS.items():
        print(f"[{experiment}] Loading preserved per-origin sufficient statistics", flush=True)
        region = run / experiment.lower()
        manifest = json.loads((region / "run_manifest.json").read_text())
        source = region / "per_initialisation.csv.gz"
        assert sha(source) == manifest["cohort_statistics_sha256"]
        for path in [
            source,
            region / "paired_block_intervals.csv",
            region / "run_manifest.json",
            region / "evidence_all_models_metrics.csv",
        ]:
            sources[str(path).replace("\\", "/")] = sha(path)
        frame = pd.read_csv(source)
        origins = np.sort(frame.init_unix.unique())
        assert len(origins) == 1412
        quarters = pd.to_datetime(origins, unit="s", utc=True).quarter.to_numpy()
        cohorts[experiment] = hashlib.sha256(origins.astype("<i8").tobytes()).hexdigest()
        grouped = {
            key: g.sort_values("init_unix")
            for key, g in frame.groupby(["space", "variable", "lead_set", "method"], sort=False)
        }
        metadata = []
        score_columns = []
        for space, variable, lead_set in sorted(set(key[:3] for key in grouped)):
            for method, reference in manifest["bootstrap_comparisons"]:
                left = grouped.get((space, variable, lead_set, method))
                right = grouped.get((space, variable, lead_set, reference))
                if left is None or right is None:
                    continue
                assert np.array_equal(left.init_unix, origins) and np.array_equal(right.init_unix, origins)
                for metric in ["MAE", "RMSE"]:
                    point, scores = paired_scores(
                        left[["abs_sum", "sq_sum", "N"]].to_numpy(),
                        right[["abs_sum", "sq_sum", "N"]].to_numpy(),
                        metric,
                    )
                    metadata.append(
                        dict(
                            experiment=experiment,
                            space=space,
                            variable=variable,
                            lead_set=lead_set,
                            method=method,
                            reference=reference,
                            metric=metric,
                            origins=len(origins),
                            **point,
                        )
                    )
                    score_columns.extend([scores[:, 0], scores[:, 1]])
        scores = np.column_stack(score_columns)
        for kind, days in VARIANTS:
            print(
                f"[{experiment}] {kind}, bandwidth {days} days: {len(metadata)} paired estimates", flush=True
            )
            if (kind, days) not in kernel_cache:
                kernel_cache[(kind, days)] = temporal_kernel(origins, days, kind)
            se, _ = standard_errors(scores, kernel_cache[(kind, days)], quarters)
            record = calibration.loc[(kind, days)]
            crit = float(record.critical_value)
            guard = float(record.guard_97_5_critical_value)
            for j, point in enumerate(metadata):
                sd, ss = se[2 * j : 2 * j + 2]
                d = point["difference_method_minus_reference"]
                s = point["skill_pct"]
                low, high = s - crit * ss, s + crit * ss
                gl, gh = s - guard * ss, s + guard * ss
                results.append(
                    dict(
                        **point,
                        kernel=kind,
                        bandwidth_days=days,
                        primary=(kind == "quadratic_spectral" and days == 14),
                        standard_error_difference=sd,
                        standard_error_skill_pct=ss,
                        critical_value=crit,
                        difference_ci_low=d - crit * sd,
                        difference_ci_high=d + crit * sd,
                        skill_ci_low_pct=low,
                        skill_ci_high_pct=high,
                        guard_reference_level=0.975,
                        guard_critical_value=guard,
                        guard_skill_low_pct=gl,
                        guard_skill_high_pct=gh,
                        direction_95=direction(low, high),
                        direction_guard=direction(gl, gh),
                        interval="linearised dependent Gaussian multiplier; fixed-design calibrated 95% reference interval",
                        centring="calendar quarter",
                        point_estimates_changed=False,
                        training_seed_uncertainty_included=False,
                        validation_fit_uncertainty_included=False,
                    )
                )
        old.append(pd.read_csv(region / "paired_block_intervals.csv"))
        frame_pooled = pd.read_csv(run / "analysis/pooled_metrics.csv")
        pooled.append(frame_pooled[frame_pooled.experiment == experiment])
    assert len(set(cohorts.values())) == 1
    if validation.get("calendar_sha256") and cohorts["UK"] != validation["calendar_sha256"]:
        raise ValueError("Synthetic calibration and evaluation calendars differ")
    intervals = pd.DataFrame(results)
    intervals.to_csv(OUT / "paired_refined_intervals.csv", index=False, float_format="%.15g")
    primary = intervals[intervals.primary].copy()
    keys = ["experiment", "space", "variable", "lead_set", "method", "reference", "metric"]
    sensitivity = []
    for key, g in intervals.groupby(keys, sort=False):
        p = g[g.primary].iloc[0]
        signs = set(g.direction_guard)
        robust = (
            p.direction_guard
            if len(signs) == 1 and p.direction_guard != "unresolved"
            else "unresolved_or_sensitive"
        )
        sensitivity.append(
            dict(
                zip(keys, key),
                skill_pct=p.skill_pct,
                primary_95_low_pct=p.skill_ci_low_pct,
                primary_95_high_pct=p.skill_ci_high_pct,
                primary_guard_low_pct=p.guard_skill_low_pct,
                primary_guard_high_pct=p.guard_skill_high_pct,
                primary_direction_95=p.direction_95,
                primary_direction_guard=p.direction_guard,
                robust_direction_all_sensitivities=robust,
                point_estimate_outside_primary_interval=not (
                    p.skill_ci_low_pct - 1e-12 <= p.skill_pct <= p.skill_ci_high_pct + 1e-12
                ),
            )
        )
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT / "comparison_sensitivity.csv", index=False, float_format="%.15g")
    original = pd.concat(old, ignore_index=True)
    old_primary = original[original.block_days.eq(14)]
    old_new = primary.merge(old_primary, on=keys, suffixes=("_refined", "_original"), validate="one_to_one")
    assert len(old_new) == len(primary)
    assert np.allclose(old_new.skill_pct_refined, old_new.skill_pct_original, rtol=1e-9, atol=1e-9)
    old_new.to_csv(OUT / "original_vs_refined_intervals.csv", index=False, float_format="%.15g")
    pooled = pd.concat(pooled, ignore_index=True)
    main_vars = ["t2m@sfc", "u10@sfc", "v10@sfc", "tp_raw"]
    supports = ["full_rollout", "anchor_windows", "matched_propagated_non_anchor_steps"]
    main = pooled[pooled.variable.isin(main_vars) & pooled.lead_set.isin(supports)].copy()
    main["display_unit"] = np.where(
        main.variable.eq("tp_raw"),
        "mm (1 h accumulation; sampled 6-hourly)",
        np.where(main.variable.str.contains("10@"), "m/s", "K"),
    )
    main["display_factor"] = np.where(main.variable.eq("tp_raw"), 1000.0, 1.0)
    main["source_unit"] = np.where(
        main.variable.eq("tp_raw"),
        "m (1 h accumulation; sampled 6-hourly)",
        np.where(main.variable.str.contains("10@"), "m/s", "K"),
    )
    main["MAE_display"] = main.MAE * main.display_factor
    main["RMSE_display"] = main.RMSE * main.display_factor
    main["interval_scope"] = np.where(
        main.space.eq("graph:subroi_01deg"),
        "main-variable per-origin errors available",
        "point estimates only: per-origin errors not saved",
    )
    main.to_csv(OUT / "controlled_metrics_all_spaces.csv", index=False, float_format="%.15g")
    controlled = []
    pairs = json.loads((RUNS["UK"] / "uk/run_manifest.json").read_text())["bootstrap_comparisons"]
    categories = {
        ("alpha1_all", "AR"): "anchors_without_fitted_alpha",
        ("A2-global-original", "alpha1_all"): "calibration_original_support",
        ("A2-granular-original", "alpha1_all"): "calibration_original_support",
        ("A2-global-matched", "maxblend_matched"): "calibration_matched_constraints",
        ("A2-granular-matched", "maxblend_matched"): "calibration_matched_constraints",
        ("A4", "A3"): "state_dependence",
    }
    for method, reference in pairs:
        left = main[main.method.eq(method)]
        right = main[main.method.eq(reference)]
        joined = left.merge(
            right,
            on=["experiment", "space", "variable", "lead_set"],
            suffixes=("", "_reference"),
            validate="one_to_one",
        )
        for row in joined.itertuples():
            for metric in ["MAE", "RMSE"]:
                em = getattr(row, metric)
                er = getattr(row, metric + "_reference")
                question = categories.get((method, reference), "additional_control")
                if method in ["A3", "A4"] and reference in ["A2-global-matched", "A2-granular-matched"]:
                    question = "learned_correction_matched_constraints"
                controlled.append(
                    dict(
                        experiment=row.experiment,
                        space=row.space,
                        variable=row.variable,
                        lead_set=row.lead_set,
                        method=method,
                        reference=reference,
                        metric=metric,
                        question=question,
                        error_method=em,
                        error_reference=er,
                        difference_method_minus_reference=em - er,
                        skill_pct=100 * (1 - em / er),
                        source_unit=row.source_unit,
                        display_unit=row.display_unit,
                        display_factor=row.display_factor,
                        error_method_display=em * row.display_factor,
                        error_reference_display=er * row.display_factor,
                        difference_display=(em - er) * row.display_factor,
                    )
                )
    contrasts = pd.DataFrame(controlled)
    contrasts = contrasts.merge(
        sensitivity.drop(columns=["skill_pct"]), on=keys, how="left", validate="one_to_one"
    )
    contrasts["inference_status"] = np.where(
        contrasts.primary_95_low_pct.notna(),
        "refined conditional inference",
        "unavailable: no per-origin errors in this space",
    )
    contrasts.to_csv(OUT / "controlled_conclusions_all_spaces.csv", index=False, float_format="%.15g")
    assert all(sha(Path(path)) == value for path, value in sources.items())
    output = dict(
        status="COMPLETE_WITH_DOCUMENTED_FINITE_SAMPLE_LIMITS",
        elapsed_seconds=time.perf_counter() - started,
        method="calendar-distance dependent Gaussian multiplier, linearised scores, quarter centring, fixed-bandwidth reference calibration",
        primary_kernel="quadratic_spectral",
        primary_bandwidth_days=14,
        sensitivity_bandwidth_days=[7, 28],
        kernel_sensitivity="bartlett 14 days",
        reference_draws=100000,
        training_seeds_changed=False,
        source_hashes=sources,
        source_files_unchanged=True,
        point_estimates_unchanged=True,
        rows=dict(intervals=len(intervals), primary=len(primary), controlled_conclusions=len(contrasts)),
        nominal_95_synthetic_coverage=[
            validation["primary_coverage_min"],
            validation["primary_coverage_max"],
        ],
        guard_synthetic_coverage=[
            validation["primary_guard_coverage_min"],
            validation["primary_guard_coverage_max"],
        ],
        interpretation="Pointwise conditional intervals; 95% reference and labelled 97.5% guard, not an exact-coverage guarantee. No multiplicity, training-seed or alpha-fit uncertainty. Other spaces have point estimates only.",
    )
    (OUT / "refinement_manifest.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "source_hashes"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
