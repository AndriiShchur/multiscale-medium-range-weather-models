# Multiscale Medium-Range Weather Models

[![Software DOI 10.5281/zenodo.25767691](https://img.shields.io/badge/Software_DOI-10.5281%2Fzenodo.25767691-176B87)](https://doi.org/10.5281/zenodo.25767691)
[![Dataset DOI 10.5281/zenodo.25755312](https://img.shields.io/badge/Dataset_DOI-10.5281%2Fzenodo.25755312-287B50)](https://doi.org/10.5281/zenodo.25755312)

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

**Initial-State Re-Anchoring (ISRA): Weather Forecasts, Model Checkpoints and Lorenz-96 Trajectories**

Zenodo, version 1.0.0 · DOI [10.5281/zenodo.25755312](https://doi.org/10.5281/zenodo.25755312)

Analyse saved forecasts on CPU without checkpoints or ERA5 shards. For the UK (`uk`)
or Ukraine (`ukr`), download `origins_and_metadata.zip` and the `val` and `test` archives
for one variable. For example, use `u10_ukr_val.zip` and `u10_ukr_test.zip` for eastward
wind over Ukraine. Extract all three into the same directory and run the command in
the dataset README.

| Prefix | Variable | Unit |
| --- | --- | --- |
| `t2m` | 2 m air temperature | K |
| `u10` | 10 m eastward wind component | m/s |
| `v10` | 10 m northward wind component | m/s |
| `tp` | Total precipitation in the hour ending at each forecast valid time | mm |

The `float32` arrays have axes (forecast origin, lead, node). The 40 leads run from
6 to 240 hours at six-hour intervals. Use `SHA256SUMS_downloads.txt` to verify downloads.

To [regenerate forecasts](scripts/analysis/README.md#forecast-attribution), extract
`checkpoints.zip` at the repository root. For Lorenz-96 replay, extract `lorenz96.zip`
under `data/` to populate `data/lorenz96/` with runs R0-R5.

## Quick start

Run from the repository root. Check the Git checkout on CPU with Python 3.10+ and Git LFS.

```bash
git lfs pull
python -m pip install PyYAML
python scripts/checks/verify_bundle.py --code-only
```

For [Lorenz-96](scripts/analysis/README.md#lorenz-96), use `generate` to simulate new
trajectories or `replay` to refit on the six archived inputs. Both modes run on CPU.

For weather inference, check that the eight [reference checkpoints](#local-checkpoints)
are in `lightning_logs/`. The training setup targets Linux with an NVIDIA GPU and CUDA 12.8.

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

## Citation

Cite the software if you use the code and the dataset if you use the archived
forecasts, checkpoints or trajectories. Cite both if you use both resources.

- **Software** — Shchur, A., & Skarga-Bandurova, I. (2026). *Multiscale Medium-Range Weather Models* (Version 1.0.0). Zenodo. [10.5281/zenodo.25767691](https://doi.org/10.5281/zenodo.25767691)
- **Dataset** — Shchur, A., & Skarga-Bandurova, I. (2026). *Initial-State Re-Anchoring (ISRA): Weather Forecasts, Model Checkpoints and Lorenz-96 Trajectories* (Version 1.0.0). Zenodo. [10.5281/zenodo.25755312](https://doi.org/10.5281/zenodo.25755312)

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata.

## Licence

[MIT](LICENSE) for the software. External datasets retain their respective terms.
