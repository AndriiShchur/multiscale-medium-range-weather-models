# Controlled experiments

Run from the repository root. These CPU checks need no ERA5 shards.
The first two work on a clean checkout after Git LFS has downloaded the graph and statistics.

```bash
python scripts/checks/verify_bundle.py --code-only
python scripts/analysis/self_check_evidence.py
```

With the separate reference checkpoints under `lightning_logs/`, also run

```bash
python scripts/checks/verify_bundle.py
python scripts/checks/check_attribution.py
```

For an interactive view, use [Weather Attribution](../../notebooks/experiments/Weather_Attribution.ipynb)
with the compact ZIP, or [Temporal Uncertainty](../../notebooks/experiments/Temporal_Uncertainty.ipynb)
for synthetic checks and optional paired inference.

## Rollout policies and cost

With validation and test shards and their window manifests, run the preflight first.
A full run measures fixed replacement, matched and unrestricted calibration, static and
dynamic gates, per-origin losses, inference time and calibration cost.

```bash
python scripts/analysis/run_controls.py --region both --preflight
python scripts/analysis/run_controls.py --region both --output-dir outputs/controls/main
```

Use `--region uk` or `--region ukr` for one region. Use a fresh directory for `--smoke`.
Use `--resume` with the original settings to reuse completed regions. The following CPU
steps use the actual origin times and preserve the original moving-block estimates.

```bash
python scripts/analysis/validate_dependent_multiplier.py --run outputs/controls/main
python scripts/analysis/refine_intervals.py --uk outputs/controls/main --ukr outputs/controls/main
```

For separate runs pass the corresponding parent folders containing `uk/` or `ukr/` and
`analysis/`. This analysis uses the quadratic-spectral kernel with quarterly centring.
The validation script can also generate the 2024 calendar when run without `--run`.

## Forecast attribution

This workflow checks the supplied weights and matched A2 statistics by hash. It requires
all monthly shards from 1980 to 2024 for the training climatology and forecasts.
Allow about 60 GB of free space for both regions, in addition to input data.

```bash
python scripts/eval/run_isra_forecasts.py --region both --check-only
python scripts/eval/run_isra_forecasts.py --region both --pilot-only
python scripts/eval/run_isra_forecasts.py --region both
python scripts/analysis/paired_forecast_comparisons.py outputs/isra/reports.zip
```

The last command uses only NumPy and accepts the report ZIP or its output directory.
The export resumes within each region. Set `--root` to locate data and checkpoints on
another machine, and `--out` to choose a dedicated result directory.
Use `--analyse-only` on the original complete export to recompute the CPU analysis.
Preserve all NPY arrays separately from the compact ZIP.

The primary 18 leads are 17–22, 25–30 and 33–38. The additional 24 leads include 9–14.
The 40-step summary includes anchor positions and excludes the sparse combination.
Intervals use a 14-day Bartlett dependent multiplier with calendar times and moving-block
sensitivity checks. RMSE gains favour the first method when positive. Negative feedback
necessity favours the output alternative in MSE.

## Lorenz-96

Run [v5](../../notebooks/experiments/ISRA_Lorenz96_Experiment_v5.ipynb) on CPU before
[robustness](../../notebooks/experiments/ISRA_Lorenz96_Robustness.ipynb).
Install NumPy, Matplotlib, threadpoolctl and a Jupyter kernel. Use the same environment,
`PROFILE = "full"` and the same `MODE` in the first code cell of each notebook.

- `MODE = "generate"` (default) uses GCC or Clang to simulate new trajectories.
  Results go to `outputs/lorenz96/full/` and `outputs/lorenz96/robustness_v5/`.
- `MODE = "replay"` loads the archived inputs without a compiler. Copy the
  `lorenz96/` directory into `data/` or set `ISRA_LORENZ_TRUTH_DIR` to its absolute
  path in both kernels. The folder must contain `R0/truth.npz` through `R5/truth.npz`.
  Each file is checked against [the reference hashes](../../configs/analysis/lorenz96_reference.json).
  Results go to `outputs/lorenz96/replay/` under `full/` and `robustness_v5/`.

R0 is the baseline. Each of R1–R5 uses a different set of training, validation and
test trajectories. Both modes refit the models and calibration. Replay preserves
the exact inputs. Floating-point differences can remain across numerical libraries.
The reference runs used Python 3.12.11, NumPy 2.4.4 and Matplotlib 3.10.9.
Use `ISRA_LORENZ_DIR` in both kernels to choose a fresh output root.
