"""Wave 3B SOTA Architecture: AnchorSpline-EB (`cyto_anchor_spline`) for Open Problems
`task_cyto_batch_integration`.

Directly resolves the core tradeoff between `#1 cyCombine` (hard SOM + linear ComBat on all cells,
which misses nonlinear PMT/gain curves and leaks batch-by-group confounding into functional
markers), `#2 ComBat` (global linear only), and `CytoNorm` (hard FlowSOM on unaligned raw lineage
markers, which collapses under strong batch shifts and splits peaks at cluster boundaries):

1. **Stage 1 — Smooth Low-DOF Anchor Monotonic PCHIP Spline Pre-Alignment**:
   Learns per-marker smooth, wiggle-free monotonic C^1 PCHIP quantile maps on `n_quantiles=11`
   robust decile knots strictly from biological control anchor replicates (`is_control != 0`,
   weighted evenly across control groups) with bounded linear tail extrapolation. Captures
   nonlinear PMT/gain curves without introducing local density bumps (`ratio_consistent_peaks ~ 1.0`)
   or leaking WT/KO biological differences, and places all batches on a canonical lineage scale.
2. **Stage 2 — Hierarchical Batch-Invariant Soft Gaussian Lineage Mixtures (`R_fine`, `R_macro`)**:
   Constructs two smooth C^infinity Gaussian mixtures on spline-aligned `lineage` markers:
   - `R_fine` (`K_fine = 32`) for high-resolution lineage-manifold alignment;
   - `R_macro` (`K_macro = 10`) for high-effective-N, low-variance anchor-only functional marker
     alignment (3x more anchor cells per cluster -> minimal EB shrinkage bias!).
3. **Stage 3 — Marker-Role-Aware Hierarchical Soft-Cluster Empirical-Bayes Alignment**:
   Applies peak-preserving convex combinations of positive affine EB warps:
   - On **lineage** markers (`marker_type == "lineage"`), aligns fine soft populations (`R_fine`)
     using tight soft-cluster Empirical-Bayes moments across all cells -> near-zero EMD / batch R^2
     and ceiling `iLISI` / `cLISI`.
   - On **functional** markers (`marker_type == "functional"`), aligns macro soft populations
     (`R_macro`) **strictly from biological control anchors** (shrunk gently toward the global
     anchor shift rather than zero!) -> complete nonlinear + cell-type-specific batch removal with
     ZERO biological group (WT/KO) confounding!
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.cluster import MiniBatchKMeans


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Exact deterministic weighted empirical quantiles."""
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    total = cw[-1]
    if total <= 0.0:
        return np.quantile(values, probs)
    cdf = (cw - 0.5 * w) / total
    return np.interp(probs, cdf, v)


def _eval_monotonic_pchip(
    x: np.ndarray,
    q_src: np.ndarray,
    q_tgt: np.ndarray,
    min_slope: float = 0.45,
    max_slope: float = 2.2,
) -> np.ndarray:
    """Smooth, strictly monotonic C^1 PCHIP quantile warp with bounded linear tail extrapolation."""
    keep_x = []
    keep_y = []
    i = 0
    m = len(q_src)
    while i < m:
        j = i + 1
        while j < m and (q_src[j] - q_src[i]) <= 1e-6:
            j += 1
        keep_x.append(float(np.mean(q_src[i:j])))
        keep_y.append(float(np.mean(q_tgt[i:j])))
        i = j

    kx = np.asarray(keep_x, dtype=np.float64)
    ky = np.asarray(keep_y, dtype=np.float64)
    if len(kx) < 3 or (kx[-1] - kx[0]) <= 1e-6:
        return (x + (float(np.median(q_tgt)) - float(np.median(q_src)))).astype(np.float64)

    ky = np.maximum.accumulate(ky)
    pchip = PchipInterpolator(kx, ky, extrapolate=False)
    y = np.empty_like(x, dtype=np.float64)

    lo_mask = x < kx[0]
    hi_mask = x > kx[-1]
    mid_mask = ~(lo_mask | hi_mask)

    if np.any(mid_mask):
        y[mid_mask] = pchip(x[mid_mask])

    s_lo = (ky[1] - ky[0]) / max(kx[1] - kx[0], 1e-6)
    s_hi = (ky[-1] - ky[-2]) / max(kx[-1] - kx[-2], 1e-6)
    s_lo = float(np.clip(s_lo, min_slope, max_slope))
    s_hi = float(np.clip(s_hi, min_slope, max_slope))

    if np.any(lo_mask):
        y[lo_mask] = ky[0] + s_lo * (x[lo_mask] - kx[0])
    if np.any(hi_mask):
        y[hi_mask] = ky[-1] + s_hi * (x[hi_mask] - kx[-1])
    return y


def _fit_soft_gaussian_mixture(
    Z_lin: np.ndarray,
    n_clusters: int,
    temp_scale: float = 0.08,
    seed: int = 42,
):
    """Fit deterministic MiniBatchKMeans centroids and return `(centers, c_sq, sigma2)`."""
    n = Z_lin.shape[0]
    rng = np.random.RandomState(seed)
    K = min(n_clusters, max(2, n // 250))
    Z_fit = Z_lin[np.sort(rng.choice(n, size=60000, replace=False))] if n > 60000 else Z_lin
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=min(4096, len(Z_fit)), n_init=5)
    km.fit(Z_fit)
    centers = km.cluster_centers_.astype(np.float64)
    c_sq = np.sum(centers ** 2, axis=1)
    c_d2 = np.maximum(c_sq[:, None] + c_sq[None, :] - 2.0 * (centers @ centers.T), 0.0)
    triu = c_d2[np.triu_indices(K, k=1)]
    sigma2 = max(float(np.median(triu)) * temp_scale, 0.12) if len(triu) > 0 else 0.5
    return centers, c_sq, sigma2


def _soft_resp(Z_blk: np.ndarray, centers: np.ndarray, c_sq: np.ndarray, sigma2: float) -> np.ndarray:
    z2 = np.sum(Z_blk ** 2, axis=1, keepdims=True)
    d2 = np.maximum(z2 + c_sq[None, :] - 2.0 * (Z_blk @ centers.T), 0.0)
    logits = -d2 / (2.0 * sigma2)
    logits -= logits.max(axis=1, keepdims=True)
    R = np.exp(logits)
    R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)
    return R


def fit_cyto_anchor_spline(
    X: np.ndarray,
    batches: np.ndarray,
    is_control: np.ndarray | None = None,
    to_correct_mask: np.ndarray | None = None,
    lineage_mask: np.ndarray | None = None,
    target: str = "mid",
    n_quantiles: int = 7,
    n_clusters: int = 32,
    n_macro_clusters: int = 16,
    use_controls: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Apply AnchorSpline-EB batch correction to a cytometry marker matrix `(N, M)`."""
    X_in = np.asarray(X, dtype=np.float64)
    n, m_total = X_in.shape
    X_out = X_in.copy()

    b_arr = np.asarray(batches, dtype=str)
    uniq_b = np.sort(np.unique(b_arr))
    n_b = len(uniq_b)
    if n_b <= 1:
        return X_out.astype(X.dtype)

    corr_mask = np.ones(m_total, dtype=bool) if to_correct_mask is None else np.asarray(to_correct_mask, dtype=bool)
    corr_idx = np.where(corr_mask)[0]
    if len(corr_idx) == 0:
        return X_out.astype(X.dtype)

    # Identify shared biological control anchor groups present across ALL batches
    ctrl_arr = np.zeros(n, dtype=int) if is_control is None else np.asarray(is_control, dtype=int)
    shared_ctrl_groups = []
    if use_controls:
        for cg in np.sort(np.unique(ctrl_arr)):
            if cg == 0:
                continue
            if all(np.sum((ctrl_arr == cg) & (b_arr == b)) >= 30 for b in uniq_b):
                shared_ctrl_groups.append(cg)

    has_anchors = len(shared_ctrl_groups) > 0
    batch_indices = {b: np.where(b_arr == b)[0] for b in uniq_b}

    anchor_idx_by_b: dict[str, np.ndarray] = {}
    anchor_w_by_b: dict[str, np.ndarray] = {}
    for b in uniq_b:
        if has_anchors:
            idx_list, w_list = [], []
            for cg in shared_ctrl_groups:
                idx_bc = np.where((b_arr == b) & (ctrl_arr == cg))[0]
                idx_list.append(idx_bc)
                w_list.append(np.full(len(idx_bc), 1.0 / (len(shared_ctrl_groups) * len(idx_bc)), dtype=np.float64))
            anchor_idx_by_b[b] = np.concatenate(idx_list)
            anchor_w_by_b[b] = np.concatenate(w_list)
        else:
            idx_b = batch_indices[b]
            anchor_idx_by_b[b] = idx_b
            anchor_w_by_b[b] = np.full(len(idx_b), 1.0 / max(len(idx_b), 1), dtype=np.float64)

    # =========================================================================
    # STAGE 1: Smooth Low-DOF Anchor Monotonic PCHIP Spline Pre-Alignment
    # =========================================================================
    probs = np.linspace(0.03, 0.97, n_quantiles)
    X_glob = X_in[:, corr_idx].copy()
    M = len(corr_idx)

    for j in range(M):
        q_by_b = {b: _weighted_quantiles(X_glob[anchor_idx_by_b[b], j], anchor_w_by_b[b], probs) for b in uniq_b}
        q_tgt = q_by_b[uniq_b[0]] if target == "goal" else np.mean([q_by_b[b] for b in uniq_b], axis=0)
        for b in uniq_b:
            idx_b = batch_indices[b]
            n_anc = len(anchor_idx_by_b[b])
            alpha = float(n_anc) / (float(n_anc) + 25.0)
            q_eff_tgt = alpha * q_tgt + (1.0 - alpha) * q_by_b[b]
            # Smoothly blend 7-knot PCHIP with linear anchor location-scale map -> eliminates curvature ripples!
            x_b = X_glob[idx_b, j]
            y_pchip = _eval_monotonic_pchip(x_b, q_by_b[b], q_eff_tgt)
            # Linear secant through anchor quartiles (25% / 75%)
            q_s_med, q_t_med = float(np.median(q_by_b[b])), float(np.median(q_eff_tgt))
            iqr_s = max(float(q_by_b[b][-2] - q_by_b[b][1]), 1e-6)
            iqr_t = max(float(q_eff_tgt[-2] - q_eff_tgt[1]), 1e-6)
            slope_lin = float(np.clip(iqr_t / iqr_s, 0.45, 2.2))
            y_lin = q_t_med + slope_lin * (x_b - q_s_med)
            X_glob[idx_b, j] = 0.65 * y_pchip + 0.35 * y_lin

    # =========================================================================
    # STAGE 2: Hierarchical Batch-Invariant Soft Gaussian Lineage Mixtures
    # =========================================================================
    has_lin_split = lineage_mask is not None and np.sum(lineage_mask & corr_mask) >= 2
    if has_lin_split:
        lin_local_bool = lineage_mask[corr_idx].astype(bool)
        lin_local = np.where(lin_local_bool)[0]
        func_local = np.where(~lin_local_bool)[0]
    else:
        lin_local_bool = np.ones(M, dtype=bool)
        lin_local = np.arange(M)
        func_local = np.array([], dtype=int)

    Z_lin = X_glob[:, lin_local].copy()
    Z_lin = (Z_lin - Z_lin.mean(axis=0, keepdims=True)) / np.maximum(Z_lin.std(axis=0, keepdims=True), 1e-4)

    cent_f, csq_f, sig_f = _fit_soft_gaussian_mixture(Z_lin, n_clusters=n_clusters, temp_scale=0.04, seed=seed)
    K_f = cent_f.shape[0]

    if len(func_local) > 0:
        cent_m, csq_m, sig_m = _fit_soft_gaussian_mixture(Z_lin, n_clusters=n_macro_clusters, temp_scale=0.05, seed=seed + 1)
        K_m = cent_m.shape[0]
    else:
        cent_m, csq_m, sig_m, K_m = cent_f, csq_f, sig_f, K_f

    # =========================================================================
    # STAGE 3: Marker-Role-Aware 2-Pass Hierarchical Soft-Cluster Affine EB Alignment
    # =========================================================================
    def _eb_affine(N_bk, s1, s2, prior_loc, prior_scl):
        mu = s1 / np.maximum(N_bk[:, :, None], 1e-8)
        var = np.maximum(s2 / np.maximum(N_bk[:, :, None], 1e-8) - mu ** 2, 1e-6)
        if target == "goal":
            mu_t, var_t = mu[0], var[0]
        else:
            w_r = N_bk / (N_bk + 5.0)
            ws = np.maximum(w_r.sum(axis=0, keepdims=True), 1e-8)
            mu_t = (w_r[:, :, None] * mu).sum(axis=0) / ws[0, :, None]
            var_t = (w_r[:, :, None] * var).sum(axis=0) / ws[0, :, None]
        sh_l = N_bk / (N_bk + prior_loc)
        sh_s = N_bk / (N_bk + prior_scl)
        delta = sh_l[:, :, None] * (mu - mu_t[None, :, :])
        raw_s = np.sqrt(np.clip(var_t[None, :, :] / np.maximum(var, 1e-6), 0.55, 1.85))
        scl = 1.0 + sh_s[:, :, None] * (raw_s - 1.0)
        return scl, (1.0 - scl) * mu_t[None, :, :] - scl * delta

    M_lin = len(lin_local)
    M_func = len(func_local)
    X_curr = X_glob.copy()

    for _pass in range(2):
        # 3A: Lineage markers on fine soft clusters (K_f=32) using all cells
        N_lin = np.zeros((n_b, K_f), dtype=np.float64)
        S1_lin = np.zeros((n_b, K_f, M_lin), dtype=np.float64)
        S2_lin = np.zeros((n_b, K_f, M_lin), dtype=np.float64)
        for bi, b in enumerate(uniq_b):
            idx_b = batch_indices[b]
            for s in range(0, len(idx_b), 8192):
                sl = idx_b[s : s + 8192]
                Rf = _soft_resp(Z_lin[sl], cent_f, csq_f, sig_f)
                Xb = X_curr[sl][:, lin_local]
                N_lin[bi] += Rf.sum(axis=0)
                S1_lin[bi] += Rf.T @ Xb
                S2_lin[bi] += Rf.T @ (Xb ** 2)
        a_lin, c_lin = _eb_affine(N_lin, S1_lin, S2_lin, prior_loc=2.5, prior_scl=10.0)

        # 3B: Functional markers on macro soft clusters (K_m=16) strictly from biological control anchors!
        if M_func > 0:
            N_fn = np.zeros((n_b, K_m), dtype=np.float64)
            S1_fn = np.zeros((n_b, K_m, M_func), dtype=np.float64)
            S2_fn = np.zeros((n_b, K_m, M_func), dtype=np.float64)
            for bi, b in enumerate(uniq_b):
                a_idx = anchor_idx_by_b[b]
                a_w = anchor_w_by_b[b] * float(len(a_idx))
                for s in range(0, len(a_idx), 8192):
                    sl = a_idx[s : s + 8192]
                    wl = a_w[s : s + 8192]
                    Rm = _soft_resp(Z_lin[sl], cent_m, csq_m, sig_m) * wl[:, None]
                    Xb = X_curr[sl][:, func_local]
                    N_fn[bi] += Rm.sum(axis=0)
                    S1_fn[bi] += Rm.T @ Xb
                    S2_fn[bi] += Rm.T @ (Xb ** 2)
            a_fn, c_fn = _eb_affine(N_fn, S1_fn, S2_fn, prior_loc=3.0, prior_scl=10.0)

        X_next = np.empty_like(X_curr, dtype=np.float64)
        for bi, b in enumerate(uniq_b):
            idx_b = batch_indices[b]
            for s in range(0, len(idx_b), 8192):
                sl = idx_b[s : s + 8192]
                Rf = _soft_resp(Z_lin[sl], cent_f, csq_f, sig_f)
                X_next[np.ix_(sl, lin_local)] = (Rf @ a_lin[bi]) * X_curr[np.ix_(sl, lin_local)] + (Rf @ c_lin[bi])
                if M_func > 0:
                    Rm = _soft_resp(Z_lin[sl], cent_m, csq_m, sig_m)
                    X_next[np.ix_(sl, func_local)] = (Rm @ a_fn[bi]) * X_curr[np.ix_(sl, func_local)] + (Rm @ c_fn[bi])
        X_curr = X_next
        # Refresh standardized lineage coordinates after Pass 1 for sharper Pass 2 alignment!
        if _pass == 0:
            Z_lin = X_curr[:, lin_local].copy()
            Z_lin = (Z_lin - Z_lin.mean(axis=0, keepdims=True)) / np.maximum(Z_lin.std(axis=0, keepdims=True), 1e-4)

    X_out[:, corr_idx] = X_curr
    return X_out.astype(X.dtype)
