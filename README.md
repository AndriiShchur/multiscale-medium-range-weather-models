# Multiscale Medium-Range Weather Models

G3 forecasts 22 atmospheric variables on global graphs refined over the UK or Ukraine.
An eight-step model produces ten-day forecasts in 40 six-hour steps. Compare autoregressive
rollout, direct anchors, fitted corrections, learned gates and output-only combinations.

## Repository

| Path | Contents |
| --- | --- |
| `configs/` | Data preparation, graph, training, evaluation and analysis settings |
| `data/graph/{uk,ukr}/`, `data/stats/{uk,ukr}/` | Meshes, remapping operators, static graphs, normalisation and matched A2 coefficients |
| `notebooks/UK/`, `notebooks/UKR/` | Regional preparation (01–07) and evaluation (12) |
| [notebooks/experiments](notebooks/experiments/) | Lorenz-96, trajectory sensitivity and weather diagnostics |
| `src/meteomesh/` | Data loaders, models, training, evaluation and attribution |
| `scripts/` | Setup, preprocessing, training, evaluation, analysis and checks |
| `lightning_logs/{uk,ukr}/` | Local checkpoints and optional training records |
| [outputs](outputs/README.md) | Local results and optional reference files |

## Reference data

**ISRA weather forecasts, model checkpoints and Lorenz-96 trajectories**, version 1.0.0.
Reserved Zenodo DOI [10.5281/zenodo.25755312](https://doi.org/10.5281/zenodo.25755312).
The DOI will resolve after publication.

Extract the archives into a common directory, preserving their internal paths.
Use `checkpoints.zip` for the eight weather checkpoints and `lorenz96.zip` for
the R0–R5 inputs. For temperature analysis, use `origins_and_metadata.zip`
and both `val` and `test` archives for the selected region. The dataset README
gives the analysis command. To regenerate the wind and precipitation forecasts,
follow [the forecast attribution workflow](scripts/analysis/README.md#forecast-attribution).

## Quick start

Run from the repository root. Check the Git checkout on CPU with Python 3.10+ and Git LFS.

```bash
git lfs pull
python -m pip install PyYAML
python scripts/checks/verify_bundle.py --code-only
```

For [Lorenz-96](scripts/analysis/README.md#lorenz-96), use `generate` to simulate new
trajectories or `replay` to refit on the six archived inputs. Both modes run on CPU.

For weather evaluation, place the separate `lightning_logs/` directory at the repository
root. The training setup targets Linux with an NVIDIA GPU and CUDA 12.8.

```bash
bash scripts/setup/setup_training_env.sh
python scripts/checks/verify_bundle.py
```

ERA5 covers training (1980–2013), validation (2014–2023) and testing (2024).
Supply monthly shards under `data/shards_g1_g2/` and `data/shards_g1_g2_ukr/` or
follow [the data guide](data/README.md). Evaluate the reference checkpoints with

```bash
python scripts/eval/evaluate_g3.py --region uk
python scripts/eval/evaluate_g3.py --region ukr
```

For retraining, use `scripts/train/` in the order D4, D8, A1, then train A3 and A4
separately from A1. Evaluation fits A2 on validation forecasts.
See [additional experiments](scripts/analysis/README.md) for controls and CPU analysis.

## Local checkpoints

Each run uses `lightning_logs/<region>/<experiment>/version_<n>/checkpoints/last.ckpt`.
Lightning can also write `metrics.csv` and `hparams.yaml` beside the `checkpoints/`
directory. The eight reference checkpoints are listed in
[the analysis configuration](configs/analysis/isra_reference.json).

| Region | Model | Experiment | Version |
| --- | --- | --- | --- |
| uk | D8 | `deterministic_g3_metric_attention_tout8_finetune_uk` | `version_0` |
| uk | A1 | `lacr_g3_a1_anchor_only_uk` | `version_0` |
| uk | A3 | `lacr_g3_a3_static_gate_rollout40_uk` | `version_0` |
| uk | A4 | `lacr_g3_a4_dynamic_band_gate_rollout40_uk` | `version_1` |
| ukr | D8 | `deterministic_g3_metric_attention_tout8_finetune_ukr` | `version_1` |
| ukr | A1 | `lacr_g3_a1_anchor_only_ukr` | `version_0` |
| ukr | A3 | `lacr_g3_a3_static_gate_rollout40_ukr` | `version_0` |
| ukr | A4 | `lacr_g3_a4_dynamic_band_gate_rollout40_ukr` | `version_0` |

D4 initialises D8 during training. A2 uses the A1 anchors and fitted coefficients
from `data/stats/<region>/`, so it has no separate checkpoint.

## Licence

[MIT](LICENSE) for the software. External datasets retain their respective terms.
