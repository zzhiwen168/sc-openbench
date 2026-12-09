# sc-openbench

Principled, strictly leakage-free, deterministic single-cell & cytometry methods benchmarked against **Open Problems in Single-Cell Analysis** (`https://openproblems.bio/`).

## Submitted Open Problems Upstream SOTA PRs

| Task | Method Component | Core Algorithm | Upstream PR |
|---|---|---|---|
| `task_denoising` | `methods/mcv_dual_spectral` | Molecular Cross-Validation Dual-Geometry Spectral Denoising (`MCV-Dual-Spectral`) | `openproblems-bio/task_denoising#42` |
| `task_spatially_variable_genes` | `methods/spectral_gp_svg` | Multi-Scale Nyström + kNN Laplacian Empirical-Bayes GP Log-Bayes-Factor (`SpectralGP-SVG`) | `openproblems-bio/task_spatially_variable_genes#9` |
| `task_predict_modality` | `methods/hybrid_kernel_pm` | Multi-View Transductive SVD/LSI + Spectral-Cached RBF KRR + Ridge + Adaptive Cosine-kNN (`HybridKernel-PM`) | `openproblems-bio/task_predict_modality#87` |
| `task_dimensionality_reduction` | `methods/global_densmap` | Intrinsic-Rank SVD + PaCMAP Init + Exact Full-Space Fuzzy-Graph Density & Global Distance Polish (`Global-DensMAP`) | `openproblems-bio/task_dimensionality_reduction#31` |
| `task_batch_integration` | `methods/harmony_eb_graph` | Unsupervised Tri-Output (`[feature, embedding, graph]`) Biological-Covariate EB + Linear Batch-Orthogonalized Harmony + Distance-Gated Fuzzy Graph (`HarmonyEB-Graph`) | `openproblems-bio/task_batch_integration#132` |
| `task_cyto_batch_integration` | `methods/cyto_anchor_spline` | Smooth Anchor Monotonic PCHIP Spline + Marker-Role-Aware Hierarchical Soft-Cluster EB (`AnchorSpline-EB`) | `openproblems-bio/task_cyto_batch_integration#156` |
| `task_spatial_decomposition` | `methods/platform_nb_deconv` | Thinning-Invariant Cumulant Negative-Binomial EM + Empirical-Bayes Platform Debiasing (`PlatformNB-Deconv`) | `openproblems-bio/task_spatial_decomposition#9` |
| `task_grn_inference` | `grn_methods/spectral_copula_grn` | Block-Schur Stabilized TF-Conditional Partial Regression + Spectral kNN Denoising + Blom Gaussian-Copula + Signed Hybrid-CLR (`SpectralCopula-GRN`) | `openproblems-bio/task_grn_inference#141` |
| `task_label_projection` | `methods/joint_scanvi_pro` | Dual-Dispersion (`gene` + `gene-batch`) Joint Transductive `SCVI -> SCANVI` + Rare-Class Specificity Marker Rescue + Probability-Space Multi-Head Latent Calibration (`JointScANVI-Pro`) | `openproblems-bio/task_label_projection#51` |
| `task_perturbation_prediction` | `methods/power_tensor_chem` | Covariate-Matched Anchor-Bilinear/SMILES Kernel Ridge + Unbiased Two-Way ANOVA PowerTucker-SVD + ChemAug-KNN + ExtraTrees + Bilinear-Gated Direct-Metric ResMLP (`PowerTensorChem-PP`) | `openproblems-bio/task_perturbation_prediction#95` |

All 10 shipped components are covered by `tests/test_sota_suite.py` (`10/10 pytest` passing) and verified 100% GREEN in official Viash Docker GitHub Actions CI before upstream submission.

## Design Principles
1. **Zero Data Leakage**: Every preprocessing step, hyperparameter grid, and class-prior adjustment is calibrated strictly inside training/reference folds or via strictly unsupervised operators.
2. **Bit-Exact Determinism & Scalability**: Every shipped pure-Python component is audited for `0.00e+00` CPU determinism and bounded memory/runtime on atlas-scale inputs (`30k–200k` cells/spots).
3. **Official Viash & Docker CI Parity**: Every method targets `openproblems/base_python:1` or `openproblems/base_pytorch_nvidia:1` and passes official `viash-actions/test` checks before upstream PR submission.

## Repository Layout
- `core/`: Reusable pure-Python/PyTorch method implementations and exact-parity metric audit helpers.
- `tests/`: Numerical parity fixtures and bit-exact determinism smoke tests (`pytest -q tests/`).
- `lockfiles/`: Pinned upstream commit SHAs and benchmark references.

## License
MIT License — see [LICENSE](LICENSE).
