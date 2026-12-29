"""Algebra checks and finite-sample coverage diagnostics on dependent synthetic errors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from dependent_multiplier import (
    NORMAL_975,
    centre_scores,
    interval,
    gaussian_reference_critical,
    metric_and_influence,
    paired_scores,
    standard_errors,
    temporal_kernel,
)

HERE = Path(__file__).resolve().parent


def wilson(successes, total):
    z = NORMAL_975
    p = successes / total
    den = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return mid - half, mid + half


def algebra_checks():
    rng = np.random.default_rng(20261204)
    times = np.cumsum(rng.integers(1, 4, size=96)) * 21600
    strata = np.repeat(np.arange(4), 24)
    left = rng.lognormal(0, 0.3, size=(96, 3))
    right = rng.lognormal(0, 0.3, size=(96, 3))
    left[:, 2] = right[:, 2] = 1
    passed = []
    for kind in ["quadratic_spectral", "bartlett"]:
        k = temporal_kernel(times, 14, kind)
        assert np.allclose(k, k.T) and np.allclose(np.diag(k), 1)
        assert np.linalg.eigvalsh(k).min() > -1e-10
        passed.append(kind + ": covariance PSD and unit endpoint variances")
    ka = temporal_kernel(np.array([0, 21600, 3 * 21600]), 14)
    kb = temporal_kernel(np.array([0, 21600, 2 * 21600]), 14)
    assert ka[0, 2] != kb[0, 2]
    passed.append("Elapsed-time gaps retained")
    for metric in ["MAE", "RMSE"]:
        p, s = paired_scores(left, right, metric)
        same, zeros = paired_scores(left, left, metric)
        assert same["skill_pct"] == same["difference_method_minus_reference"] == 0 and np.allclose(zeros, 0)
        swapped, ss = paired_scores(right, left, metric)
        assert np.allclose(ss[:, 0], -s[:, 0])
        assert np.isclose(
            swapped["difference_method_minus_reference"], -p["difference_method_minus_reference"]
        )
        converted_left = left.copy()
        converted_right = right.copy()
        converted_left[:, 0] *= 1000
        converted_right[:, 0] *= 1000
        converted_left[:, 1] *= 1000**2
        converted_right[:, 1] *= 1000**2
        pc, sc = paired_scores(converted_left, converted_right, metric)
        assert np.allclose(sc[:, 0], s[:, 0] * 1000) and np.allclose(sc[:, 1], s[:, 1])
        assert np.isclose(pc["skill_pct"], p["skill_pct"])
        # Derivative under an infinitesimal empirical-distribution contamination.
        for i in [0, 35, 95]:
            delta = 1e-7
            w = np.full(96, (1 - delta) / 96)
            w[i] += delta

            def value(data):
                a = (w * data[:, 0]).sum() / (w * data[:, 2]).sum()
                m = (w * data[:, 1]).sum() / (w * data[:, 2]).sum()
                return a if metric == "MAE" else np.sqrt(m)

            em, er = value(left), value(right)
            numerical = np.array(
                [
                    (em - er - p["difference_method_minus_reference"]) / delta,
                    (100 * (1 - em / er) - p["skill_pct"]) / delta,
                ]
            )
            assert np.allclose(numerical, s[i], rtol=1e-4, atol=2e-5)
        k = temporal_kernel(times, 14)
        se, centred = standard_errors(s, k, strata)
        for q in np.unique(strata):
            assert np.allclose(centred[strata == q].mean(axis=0), 0)
        # Simulate the Gaussian multipliers only for validation; published
        # intervals use their exact conditional Gaussian quantiles.
        factor = np.linalg.cholesky(k + np.eye(len(k)) * 1e-11)
        noise = rng.normal(size=(15000, len(k)))
        draws = (noise @ factor.T) @ centred / len(k)
        assert np.allclose(draws.std(axis=0), se, rtol=0.035, atol=1e-10)
        assert np.max(np.abs(draws.mean(axis=0) / np.maximum(se, 1e-15))) < 0.04
        passed.append(metric + ": identical/swap/unit/derivative/quarter/Monte Carlo checks")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=600)
    parser.add_argument(
        "--run",
        type=Path,
        help="Controls directory with uk/per_initialisation.csv.gz. Defaults to the deterministic 2024 calendar.",
    )
    parser.add_argument("--out", type=Path, default=HERE.parents[1] / "outputs/intervals")
    args = parser.parse_args()
    OUTPUT = args.out
    OUTPUT.mkdir(parents=True, exist_ok=True)
    passed = algebra_checks()
    if args.run:
        source = args.run / "uk/per_initialisation.csv.gz"
        times = np.sort(pd.read_csv(source, usecols=["init_unix"]).init_unix.unique())
    else:
        import sys
        from datetime import timezone

        sys.path.insert(0, str(HERE.parents[1] / "src"))
        from meteomesh.attribution.make_origins import origins

        times = np.array([int(t.replace(tzinfo=timezone.utc).timestamp()) for t in origins(2024, 2024)])
        source = None
    slots = ((times - times.min()) // 21600).astype(int)
    strata = pd.to_datetime(times, unit="s", utc=True).quarter.to_numpy()
    variants = [
        ("quadratic_spectral", 14),
        ("quadratic_spectral", 7),
        ("quadratic_spectral", 28),
        ("bartlett", 14),
    ]
    kernels = {(name, days): temporal_kernel(times, days, name) for name, days in variants}
    criticals = {}
    guards = {}
    calibration = []
    for key, k in kernels.items():
        critical, record = gaussian_reference_critical(k, strata)
        criticals[key] = critical
        guards[key] = record["guard_97_5_critical_value"]
        calibration.append(dict(kernel=key[0], bandwidth_days=key[1], **record))
    pd.DataFrame(calibration).to_csv(OUTPUT / "reference_calibration.csv", index=False)
    rng = np.random.default_rng(20261204)
    length = int(slots.max()) + 1
    burn = 500
    n = len(times)
    sim = args.simulations
    rows = []
    started = time.perf_counter()
    cases = ["iid", "ar08", "overlap40", "seasonal_overlap40", "null_overlap40"]
    for case in cases:
        print(f"Synthetic coverage: {case}, {sim} series", flush=True)
        innovations = rng.normal(size=(2, length + burn, sim))
        if case == "ar08":
            states = lfilter([np.sqrt(1 - 0.8**2)], [1, -0.8], innovations, axis=1)
        elif "overlap" in case:
            states = lfilter(np.ones(40) / np.sqrt(40), [1], innovations, axis=1)
        else:
            states = innovations
        z = states[:, burn:][:, slots]
        scale = 1 + 0.45 * np.sin(2 * np.pi * slots / (366 * 4)) if "seasonal" in case else np.ones(n)
        reference_scale = 1.3
        method_scale = 1.3 if case.startswith("null") else 1.2
        reference = reference_scale * scale[:, None] * z[0]
        method = method_scale * scale[:, None] * (0.85 * z[0] + np.sqrt(1 - 0.85**2) * z[1])
        counts = np.ones_like(method)
        for metric in ["MAE", "RMSE"]:
            ep, es = metric_and_influence(np.abs(method), method**2, counts, metric)
            rp, rs = metric_and_influence(np.abs(reference), reference**2, counts, metric)
            observed_diff = ep - rp
            observed_skill = 100 * (1 - ep / rp)
            ds = es - rs
            ss = -100 * es / rp + 100 * ep * rs / rp**2
            true_unit = np.sqrt(2 / np.pi) * scale.mean() if metric == "MAE" else np.sqrt(np.mean(scale**2))
            true_diff = (method_scale - reference_scale) * true_unit
            true_skill = 100 * (1 - method_scale / reference_scale)
            scores = np.column_stack([ds, ss])
            for (kind, days), k in kernels.items():
                se, _ = standard_errors(scores, k, strata)
                for stat, point, true, errors in [
                    ("difference", observed_diff, true_diff, se[:sim]),
                    ("skill_pct", observed_skill, true_skill, se[sim:]),
                ]:
                    critical = criticals[(kind, days)]
                    covered = np.abs(point - true) <= critical * errors
                    coverage = covered.mean()
                    lo, hi = wilson(int(covered.sum()), sim)
                    guard_covered = np.abs(point - true) <= guards[(kind, days)] * errors
                    guard_lo, guard_hi = wilson(int(guard_covered.sum()), sim)
                    rows.append(
                        dict(
                            scenario=case,
                            metric=metric,
                            statistic=stat,
                            kernel=kind,
                            bandwidth_days=days,
                            simulations=sim,
                            nominal_coverage=0.95,
                            empirical_coverage=coverage,
                            coverage_mc_low=lo,
                            coverage_mc_high=hi,
                            critical_value=critical,
                            mean_point_bias=float(np.mean(point - true)),
                            mean_interval_width=float(np.mean(2 * critical * errors)),
                            guard_nominal_reference_coverage=0.975,
                            guard_empirical_coverage=float(guard_covered.mean()),
                            guard_coverage_mc_low=guard_lo,
                            guard_coverage_mc_high=guard_hi,
                            nominal_coverage_inside_MC_interval=lo <= 0.95 <= hi,
                            coverage_warning=coverage < 0.90,
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "synthetic_coverage.csv", index=False)
    main = frame[frame.kernel.eq("quadratic_spectral") & frame.bandwidth_days.eq(14)]
    record = dict(
        status="IMPLEMENTATION_CHECKS_PASS",
        model_training_seeds_modified=False,
        simulation_rng_seed=20261204,
        synthetic_series_per_case=sim,
        algebra_checks=passed,
        primary_coverage_min=float(main.empirical_coverage.min()),
        primary_coverage_max=float(main.empirical_coverage.max()),
        primary_below_90_percent=int(main.coverage_warning.sum()),
        primary_guard_coverage_min=float(main.guard_empirical_coverage.min()),
        primary_guard_coverage_max=float(main.guard_empirical_coverage.max()),
        elapsed_seconds=time.perf_counter() - started,
        source_timestamp_file_sha256=hashlib.sha256(source.read_bytes()).hexdigest() if source else None,
        calendar_sha256=hashlib.sha256(times.astype("<i8").tobytes()).hexdigest(),
        interpretation="Coverage is an empirical finite-sample diagnostic, not proof of nominal coverage for weather errors. Coverage rows and Monte Carlo intervals must accompany the inference specification.",
    )
    (OUTPUT / "synthetic_validation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
