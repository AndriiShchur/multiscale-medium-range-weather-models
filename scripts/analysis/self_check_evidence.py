"""Synthetic numerical checks; these are not weather experiment results."""

from __future__ import annotations
import csv
from datetime import datetime, timezone
import gzip
import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import numpy as np
from checkpoint_reader import Reader
from evidence_math import coefficient_policies, moving_block_indices, pooled_error

HERE = Path(__file__).resolve().parent


def main():
    checks = []
    # An unconstrained optimum of 0.8 must be capped to 0.25/0.5 in the
    # matched granular control. The matched global scalar is clipped per cell.
    stats = np.zeros((5, 2, 2, 3, 4))
    stats[..., 0] = 0.64
    stats[..., 1] = 0.8
    stats[..., 2] = 1
    stats[..., 3] = 1
    caps = np.broadcast_to(np.array([0, 0.5, 0.75, 1, 1])[:, None, None, None], stats.shape[:-1]).copy()
    caps[:, :, 1, :] *= 0.5
    fitted = coefficient_policies(stats, caps)
    assert np.allclose(fitted["original_granular"], 0.8)
    assert np.allclose(fitted["matched_granular"], np.minimum(0.8, caps))
    assert np.all(fitted["matched_global"] <= caps)
    assert np.isclose(fitted["matched_global_alpha"], 0.8)
    assert np.allclose(fitted["matched_global"], np.minimum(0.8, caps))
    assert np.all(fitted["matched_granular"][0] == 0)
    checks.append("constrained calibration optima and disabled first horizon")
    rng = np.random.default_rng(7)
    random_stats = stats.copy()
    random_stats[..., 1] = rng.normal(0.4, 0.4, size=caps.shape)
    random_stats[..., 2] = rng.uniform(0.2, 3, size=caps.shape)
    optimum = coefficient_policies(random_stats, caps)["matched_global_alpha"]
    grid = np.linspace(0, 1, 5001)[:, None]
    coeff = np.minimum(grid, caps.ravel()[None, :])
    loss = (
        -2 * random_stats[..., 1].ravel()[None, :] * coeff + random_stats[..., 2].ravel()[None, :] * coeff**2
    ).sum(axis=1)
    chosen = np.minimum(optimum, caps)
    chosen_loss = np.sum(-2 * random_stats[..., 1] * chosen + random_stats[..., 2] * chosen**2)
    assert chosen_loss <= loss.min() + 1e-10
    checks.append("piecewise global constrained fit against an independent dense search")
    zeros = coefficient_policies(np.zeros_like(stats), caps)
    assert not np.any(zeros["matched_granular"])
    negative = stats.copy()
    negative[..., 1] = -1
    assert np.all(coefficient_policies(negative, caps)["original_granular"] == 0)
    checks.append("zero-denominator and negative-optimum handling")

    def rollout(alpha, active):
        state = np.array([-1.0, 0.0])
        chunks = []
        for block, horizon in enumerate([8, 16, 24, 32, 40]):
            chunk = state[-1] + np.arange(1, 9, dtype=float)
            anchor = np.array([horizon + 20.0, horizon + 21.0])
            if horizon in active:
                chunk[-2:] += alpha * (anchor - chunk[-2:])
            chunks.append(chunk)
            state = chunk[-2:]
        return np.concatenate(chunks)

    ar = rollout(0, {8, 16, 24, 32, 40})
    full = rollout(1, {8, 16, 24, 32, 40})
    matched = rollout(1, {16, 24, 32, 40})
    assert np.array_equal(ar[:6], full[:6]) and np.array_equal(ar[:14], matched[:14])
    assert np.array_equal(full[[6, 7]], [28, 29]) and full[8] != ar[8]
    assert np.array_equal(matched[[14, 15]], [36, 37]) and matched[16] != ar[16]
    checks.append("alpha=1 anchors, recursive feedback, and matched correction support")
    times = np.r_[np.arange(120) * 21600, 10_000_000 + np.arange(120) * 21600]
    draws = moving_block_indices(times, 28, 200, 42)
    assert np.all(draws[:, :120] < 120) and np.all(draws[:, 120:] >= 120)
    assert np.array_equal(draws, moving_block_indices(times, 28, 200, 42))
    season_draws = moving_block_indices(
        np.arange(240) * 21600, 28, 100, 42, strata=np.r_[np.zeros(120), np.ones(120)]
    )
    assert np.all(season_draws[:, :120] < 120) and np.all(season_draws[:, 120:] >= 120)
    try:
        moving_block_indices(times, 121, 10, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Short time segments were silently crossed")
    checks.append("paired time blocks, gap boundaries, reproducibility and short-segment rejection")
    n = np.array([1, 3])
    mae, rmse = pooled_error(np.array([1, 9]), np.array([1, 27]), n)
    assert mae == 2.5 and np.isclose(rmse, np.sqrt(7))
    checks.append("count-weighted error pooling before square roots")
    try:
        Reader(io.BytesIO(pickle.dumps(eval))).load()
    except pickle.UnpicklingError:
        pass
    else:
        raise AssertionError("Checkpoint reader accepted an executable global")
    checks.append("checkpoint pickle allowlist rejects executable globals")
    with tempfile.TemporaryDirectory(prefix="g3_evidence_selfcheck_") as folder:
        folder = Path(folder)
        manifest = dict(
            status="COMPLETE",
            test_scope="full_test",
            experiment="SYNTHETIC",
            bootstrap_comparisons=[["method", "reference"]],
        )
        (folder / "run_manifest.json").write_text(json.dumps(manifest))
        fields = ["space", "variable", "lead_set", "method", "init_unix", "abs_sum", "sq_sum", "N"]
        base = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())
        with gzip.open(folder / "per_initialisation.csv.gz", "wt", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for i in range(240):
                error = 1 + i / 240
                for method, factor in [("method", 0.9), ("reference", 1.0)]:
                    writer.writerow(
                        dict(
                            space="graph:subroi_01deg",
                            variable="t2m@sfc",
                            lead_set="full_rollout",
                            method=method,
                            init_unix=base + i * 21600,
                            abs_sum=error * factor,
                            sq_sum=(error * factor) ** 2,
                            N=1,
                        )
                    )
        subprocess.run(
            [
                sys.executable,
                str(HERE / "bootstrap_differences.py"),
                "--run-dir",
                str(folder),
                "--replicates",
                "100",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with (folder / "paired_block_intervals.csv").open() as handle:
            results = list(csv.DictReader(handle))
        assert len(results) == 6
        assert all(
            np.isclose(float(row["skill_ci_low_pct"]), 10) and np.isclose(float(row["skill_ci_high_pct"]), 10)
            for row in results
        )
    checks.append("end-to-end bootstrap CLI on a paired proportional-error fixture")
    record = dict(
        status="PASS",
        scope="synthetic implementation validation only; no weather inference executed",
        checks=checks,
    )

    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
