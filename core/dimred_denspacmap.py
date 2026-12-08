"""Wave 1B: DensPaCMAP — Intrinsic-Rank SVD + PaCMAP + Differentiable Local-Density & Global-Distance Polish.

Strictly unsupervised dimensionality reduction for Open Problems `task_dimensionality_reduction`:
1. Horn's Parallel Analysis (single-permutation Marchenko-Pastur null edge) selects
   the intrinsic SVD rank k* in [20, 80] automatically per dataset.
2. PaCMAP (PCA-initialized) produces a topology-preserving 2D layout balancing
   local cluster separation (NMI/ARI/trustworthiness/Q_local) and global geometry
   (Q_global / waypoint distance correlation).
3. A lightweight, differentiable PyTorch refinement optimizes a regularized joint
   objective preserving PaCMAP structure + global pairwise distances while matching
   high-dimensional fuzzy-kNN local log-radii (density preservation).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors


def _select_intrinsic_svd_rank(
    X: np.ndarray | sp.spmatrix,
    k_min: int = 20,
    k_max: int = 80,
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Select intrinsic signal rank k* via 1-permutation parallel analysis on subsample."""
    n_cells, n_genes = X.shape
    k_cap = min(k_max, n_cells - 2, n_genes - 2)
    if k_cap <= k_min:
        svd = TruncatedSVD(n_components=max(2, k_cap), random_state=seed)
        return svd.fit_transform(X).astype(np.float32), max(2, k_cap)

    svd = TruncatedSVD(n_components=k_cap, random_state=seed)
    Z_full = svd.fit_transform(X).astype(np.float32)
    s_obs = svd.singular_values_

    # Subsample up to 2000 cells for fast permutation noise-floor estimation
    rng = np.random.RandomState(seed)
    n_sub = min(n_cells, 2000)
    idx = rng.choice(n_cells, size=n_sub, replace=False) if n_cells > n_sub else np.arange(n_cells)
    X_sub = X[idx].toarray().astype(np.float32) if sp.issparse(X) else np.asarray(X[idx], dtype=np.float32)
    X_sub -= X_sub.mean(axis=0, keepdims=True)
    # Permute entries independently per column (destroys biological correlation, preserves marginals)
    X_perm = X_sub.copy()
    for g in range(X_perm.shape[1]):
        rng.shuffle(X_perm[:, g])
    svd_null = TruncatedSVD(n_components=min(5, k_cap), random_state=seed)
    svd_null.fit(X_perm)
    # Scale null top singular value from n_sub to n_cells by sqrt(n_cells / n_sub)
    s_null_edge = float(svd_null.singular_values_[0]) * np.sqrt(float(n_cells) / float(n_sub))

    k_star = int(np.sum(s_obs > 1.05 * s_null_edge))
    k_star = int(np.clip(k_star, min(k_min, k_cap), k_cap))
    return Z_full[:, :k_star], k_star


def _highdim_fuzzy_local_radii(
    Z: np.ndarray,
    n_neighbors: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute high-D adaptive-bandwidth fuzzy kNN graph (indices, normalized weights, log local radii)."""
    n_cells = Z.shape[0]
    k_nn = min(n_neighbors + 1, n_cells)
    nn = NearestNeighbors(n_neighbors=k_nn, metric="euclidean", n_jobs=-1)
    nn.fit(Z)
    dists, idxs = nn.kneighbors(Z)
    # Exclude self (index 0)
    d = dists[:, 1:].astype(np.float32)
    nbr = idxs[:, 1:].astype(np.int64)
    rho = d[:, 0:1]
    sigma = np.maximum(np.median(d - rho, axis=1, keepdims=True), 1e-6)
    w = np.exp(-np.maximum(d - rho, 0.0) / sigma)
    w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    w_norm = (w / w_sum).astype(np.float32)
    r_o = np.log(1e-8 + np.sum(w_norm * d, axis=1)).astype(np.float32)
    return nbr, w_norm, r_o


def _pearson_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    am = a - a.mean()
    bm = b - b.mean()
    denom = torch.sqrt((am * am).sum().clamp_min(1e-12) * (bm * bm).sum().clamp_min(1e-12))
    return (am * bm).sum() / denom


def fit_denspacmap(
    X_norm: np.ndarray | sp.spmatrix,
    use_intrinsic_svd: bool = True,
    use_density_polish: bool = True,
    lambda_dens: float = 0.8,
    lambda_glob: float = 0.4,
    n_polish_steps: int = 120,
    n_neighbors_dens: int = 30,
    seed: int = 0,
    device: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Compute 2D DensPaCMAP embedding with full ablation toggles."""
    import pacmap

    n_cells = X_norm.shape[0]
    if use_intrinsic_svd:
        Z, k_star = _select_intrinsic_svd_rank(X_norm, k_min=20, k_max=80, seed=seed)
    else:
        k_star = min(50, n_cells - 2, X_norm.shape[1] - 2)
        Z = TruncatedSVD(n_components=k_star, random_state=seed).fit_transform(X_norm).astype(np.float32)

    # 1) PaCMAP base 2D embedding (deterministic PCA init)
    n_nb_pm = min(15, max(5, n_cells // 20))
    reducer = pacmap.PaCMAP(
        n_components=2,
        n_neighbors=n_nb_pm,
        MN_ratio=0.5,
        FP_ratio=2.0,
        random_state=seed,
        apply_pca=False,
    )
    Y0 = reducer.fit_transform(Z, init="pca").astype(np.float32)

    if not use_density_polish or n_cells < 20:
        return Y0, {"k_star": k_star, "polish": False}

    # 2) Differentiable Local-Density & Global-Distance Polish
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    nbr, w_norm, r_o = _highdim_fuzzy_local_radii(Z, n_neighbors=n_neighbors_dens)

    # Sample deterministic global pairs for global pairwise distance correlation preservation
    rng = np.random.RandomState(seed)
    n_pairs = min(40000, n_cells * 8)
    p_i = rng.randint(0, n_cells, size=n_pairs)
    p_j = rng.randint(0, n_cells, size=n_pairs)
    valid = p_i != p_j
    p_i, p_j = p_i[valid], p_j[valid]
    d_hd_pairs = np.linalg.norm(Z[p_i] - Z[p_j], axis=1).astype(np.float32)

    # Standardize Y0 for well-conditioned optimization
    y_mean = Y0.mean(axis=0, keepdims=True)
    y_std = float(np.std(Y0)) + 1e-6
    Y0_n = ((Y0 - y_mean) / y_std).astype(np.float32)

    Y0_t = torch.from_numpy(Y0_n).to(dev)
    Y_t = torch.nn.Parameter(Y0_t.clone())
    nbr_t = torch.from_numpy(nbr).to(dev)
    w_t = torch.from_numpy(w_norm).to(dev)
    ro_t = torch.from_numpy(r_o).to(dev)
    pi_t = torch.from_numpy(p_i.astype(np.int64)).to(dev)
    pj_t = torch.from_numpy(p_j.astype(np.int64)).to(dev)
    dhd_t = torch.from_numpy(d_hd_pairs).to(dev)

    opt = torch.optim.Adam([Y_t], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_polish_steps, eta_min=0.003)

    for _ in range(n_polish_steps):
        opt.zero_grad(set_to_none=True)
        # Differentiable local weighted radius in 2D over high-D fuzzy kNN graph
        diffs = Y_t.unsqueeze(1) - Y_t[nbr_t]  # (N, k, 2)
        d2d_loc = torch.sqrt((diffs * diffs).sum(dim=-1) + 1e-8)
        re_t = torch.log(1e-6 + (w_t * d2d_loc).sum(dim=1))
        corr_dens = _pearson_torch(re_t, ro_t)

        # Global pairwise distance correlation
        dp = Y_t[pi_t] - Y_t[pj_t]
        d2d_glob = torch.sqrt((dp * dp).sum(dim=-1) + 1e-8)
        corr_glob = _pearson_torch(d2d_glob, dhd_t)

        # Soft PaCMAP topology anchor (prevents cluster merging/folding)
        anchor = ((Y_t - Y0_t) ** 2).mean()

        loss = anchor - lambda_dens * corr_dens + lambda_glob * (1.0 - corr_glob)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        Y_out = (Y_t.detach().cpu().numpy() * y_std + y_mean).astype(np.float32)
        final_corr_d = float(corr_dens.item())
        final_corr_g = float(corr_glob.item())

    del Y0_t, Y_t, nbr_t, w_t, ro_t, pi_t, pj_t, dhd_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return Y_out, {
        "k_star": k_star,
        "polish": True,
        "train_dens_corr": round(final_corr_d, 4),
        "train_glob_corr": round(final_corr_g, 4),
    }
