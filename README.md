# sc-openbench

Principled, strictly leakage-free, reproducible single-cell methods benchmarked against **Open Problems in Single-Cell Analysis** (`openproblems.bio`).

## Design Principles
1. **Zero Data Leakage**: Every preprocessing step (feature selection, scaling, SVD/PCA, hyperparameter tuning, class-prior calibration) is fitted strictly inside training folds / reference datasets. Query sets in label projection are inferred strictly cell-by-cell (`inductive`).
2. **Task-Level Generalization**: All hyperparameters are either fixed or self-calibrated inside each dataset via nested cross-validation (e.g., nested molecular binomial thinning for denoising; donor/batch GroupKFold for label projection). Zero per-dataset hardcoding.
3. **Official Parity & Container Reproducibility**: Every component ships with a Viash `config.vsh.yaml` targeting `openproblems/base_python:1` / `openproblems/base_pytorch_nvidia`, pinned dependencies, unit fixtures, and single-module ablation logs.

## Repository Layout
- `core/`: Reusable pure-Python/PyTorch method implementations and exact-parity metric audit helpers.
- `viash/`: OpenProblems-compliant Viash component wrappers (`config.vsh.yaml` + `script.py`).
- `tests/`: Hand-verified numerical fixtures (Poisson NLL directionality, Spearman ties/constant/NaN parity) and end-to-end schema checks.
- `lockfiles/`: Pinned upstream commit SHAs, dataset snapshots, and environment lockfiles.
- `docs/`: Mathematical derivations, single-module ablations, resource profiles, and pretraining corpus audits.

## License
MIT License — see [LICENSE](LICENSE).
