"""Wave 1A v4: Dual-Geometry MCV Spectral + Low-Rank Softmax-Poisson Denoiser.

Mathematical Foundation (100% unsupervised, strictly within input_train, zero leakage):
1. Dual-Geometry Specialization:
   - Poisson NLL / Deviance is uniquely minimized in expectation by the LINEAR rate
     estimator E[p_ij | manifold]. We construct a Poisson-optimal head combining
     non-negative polynomial spectral diffusion in linear probability space
     sum_{t=0}^T w_t P^t (X / lib) with GPU Low-Rank Softmax-Poisson factorization.
   - Variance-stabilized MSE (log1p-CP10K) is minimized by concave-space conditional
     expectations. We construct an MSE-optimal head over adaptive alpha-decaying
     Markov graphs (Laplacian decay=1 & Gaussian decay=2, sqrt & log1p-CP10K graph
     geometries) with polynomial spectral filters in sqrt / log1p-CP10K spaces.
2. Dynamic-Range Normalized Pareto Fusion via Molecular Cross-Validation (MCV):
   - Instead of raw unscaled ratios (which overweight Deviance when Deviance has a
     larger relative drop than MSE), each MCV metric is normalized by its own observed
     improvement span [min_achievable, no_denoising_baseline], giving true 50/50
     Pareto balance across arbitrary sequencing depths and gene counts.
   - Searches arithmetic & soft-geometric convex fusions between the Poisson-optimal
     and MSE-optimal heads strictly on held-out MCV molecules B.
3. Optional depth-matched sub-thinning (`mse_eval_thin_q`) for MSE head validation
   is exposed as a clean ablation switch (default 1.0 = exact symmetric 50/50 MCV).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from core.denoising_mcv_lowrank import (
    _log1p_cp10k_np,
    fit_lowrank_softmax_poisson,
    split_molecules_binomial,
)


def _compute_graph_embedding(
    counts: np.ndarray,
    n_pcs: int = 80,
    graph_space: str = "log10k",
    seed: int = 0,
    dev: torch.device | None = None,
) -> np.ndarray:
    """Compute centered PCA/SVD cell embedding once per graph_space (GPU svd_lowrank when available)."""
    X = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = X.shape
    k_pc = min(n_pcs, n_cells - 1, n_genes - 1)
    if dev is not None and dev.type == "cuda":
        with torch.no_grad():
            Xt = torch.from_numpy(X).to(dev)
            rs = Xt.sum(dim=1, keepdim=True).clamp_min(1.0)
            if graph_space == "sqrt":
                X_vs = torch.sqrt((Xt / rs).clamp_min(0.0) * 10000.0)
            else:
                X_vs = torch.log1p((Xt / rs).clamp_min(0.0) * 10000.0)
            X_vs.sub_(X_vs.mean(dim=0, keepdim=True))
            torch.manual_seed(seed)
            q_dim = min(k_pc + 10, n_cells - 1, n_genes - 1)
            U, S, _ = torch.svd_lowrank(X_vs, q=q_dim, niter=3)
            emb = (U[:, :k_pc] * S[:k_pc]).cpu().numpy().astype(np.float32)
            del Xt, X_vs, U, S
            torch.cuda.empty_cache()
            return emb
    if graph_space == "sqrt":
        rs = X.sum(axis=1, keepdims=True)
        rs = np.where(rs > 0, rs, 1.0)
        X_vs = np.sqrt(np.clip(X / rs, 0.0, None) * 10000.0).astype(np.float32)
    else:
        X_vs = _log1p_cp10k_np(X).astype(np.float32)
    X_vs -= X_vs.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=k_pc, random_state=seed)
    return svd.fit_transform(X_vs).astype(np.float32)


def _build_markov_from_emb(
    emb: np.ndarray,
    n_neighbors: int = 20,
    decay: float = 1.0,
    bw_frac: float = 0.33,
) -> sp.csr_matrix:
    """Build symmetric adaptive-bandwidth alpha-decaying Markov operator P from embedding."""
    n_cells = emb.shape[0]
    k_nn = min(n_neighbors, max(2, n_cells - 1))
    nn = NearestNeighbors(n_neighbors=k_nn, metric="euclidean", n_jobs=-1)
    nn.fit(emb)
    dists, idxs = nn.kneighbors(emb)

    bw_idx = max(1, min(k_nn - 1, int(round(k_nn * bw_frac))))
    sigma = np.maximum(dists[:, bw_idx : bw_idx + 1], 1e-6)
    weights = np.exp(-np.power(dists / sigma, decay))

    rows = np.repeat(np.arange(n_cells), k_nn)
    cols = idxs.ravel()
    W = sp.csr_matrix((weights.ravel(), (rows, cols)), shape=(n_cells, n_cells), dtype=np.float32)
    W = 0.5 * (W + W.T)
    rs = np.asarray(W.sum(axis=1)).ravel()
    rs = np.where(rs > 0, rs, 1.0)
    return (sp.diags(1.0 / rs) @ W).tocsr()


def _build_markov_operator_v4(
    counts: np.ndarray,
    n_pcs: int = 80,
    n_neighbors: int = 20,
    decay: float = 1.0,
    graph_space: str = "log10k",
    bw_frac: float = 0.33,
    seed: int = 0,
    emb_cache: dict | None = None,
    dev: torch.device | None = None,
) -> sp.csr_matrix:
    """Build symmetric adaptive-bandwidth alpha-decaying Markov operator P (caching SVD per graph_space)."""
    key = (id(counts), graph_space, n_pcs, seed)
    if emb_cache is not None and key in emb_cache:
        emb = emb_cache[key]
    else:
        emb = _compute_graph_embedding(counts, n_pcs=n_pcs, graph_space=graph_space, seed=seed, dev=dev)
        if emb_cache is not None:
            emb_cache[key] = emb
    return _build_markov_from_emb(emb, n_neighbors=n_neighbors, decay=decay, bw_frac=bw_frac)


def _csr_to_torch_sparse(mat: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    val = torch.tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, size=coo.shape, device=device).coalesce()


def _fwd_t(P_raw: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "linear":
        return P_raw * 10000.0
    elif mode == "sqrt":
        return torch.sqrt(P_raw * 10000.0)
    elif mode == "log10k":
        return torch.log1p(P_raw * 10000.0)
    raise ValueError(mode)


def _inv_t(Y: torch.Tensor, mode: str) -> torch.Tensor:
    Y = Y.clamp_min(0.0)
    if mode == "linear":
        return Y / 10000.0
    elif mode == "sqrt":
        return (Y * Y) / 10000.0
    elif mode == "log10k":
        return torch.expm1(Y) / 10000.0
    raise ValueError(mode)


def _solve_nnls_poly_gpu(
    basis: list[torch.Tensor],
    target: torch.Tensor,
    ridge: float = 1e-4,
    sum_to_one: bool = False,
) -> np.ndarray:
    K = len(basis)
    n_elem = float(target.numel())
    G = np.zeros((K, K), dtype=np.float64)
    c = np.zeros(K, dtype=np.float64)
    for i in range(K):
        bi = basis[i]
        c[i] = float((bi * target).sum().item()) / n_elem
        for j in range(i, K):
            g_ij = float((bi * basis[j]).sum().item()) / n_elem
            G[i, j] = G[j, i] = g_ij

    scale = max(float(np.trace(G)) / K, 1e-8)
    G_n = G / scale + ridge * np.eye(K)
    c_n = c / scale
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}] if sum_to_one else ()
    res = minimize(
        lambda w: 0.5 * float(w @ G_n @ w) - float(c_n @ w),
        x0=np.full(K, 1.0 / K),
        jac=lambda w: G_n @ w - c_n,
        bounds=[(0.0, 2.0)] * K,
        constraints=cons,
        method="SLSQP" if sum_to_one else "L-BFGS-B",
    )
    w = np.clip(res.x, 0.0, None)
    if w.sum() <= 1e-8:
        w = np.zeros(K)
        w[min(2, K - 1)] = 1.0
    if sum_to_one:
        w = w / w.sum()
    return w


@dataclass
class DualGeometryMCVResult:
    denoised: np.ndarray
    selected_config: dict
    summary_mcv: dict


def mcv_dual_geometry_denoise(
    counts: np.ndarray,
    mcv_split_p: float = 0.5,
    mse_eval_thin_q: float = 1.0,
    max_t: int = 5,
    graph_grid: tuple[tuple[int, float, str], ...] = (
        (15, 1.0, "sqrt"),
        (15, 1.0, "log10k"),
        (30, 1.0, "log10k"),
        (20, 2.0, "log10k"),
    ),
    eps_grid: tuple[float, ...] = (0.0, 0.0005, 0.002),
    lr_rank: int = 32,
    lr_wd: float = 1e-3,
    seed: int = 0,
    device: str | None = None,
) -> DualGeometryMCVResult:
    """Dual-Geometry MCV Spectral + Low-Rank Softmax-Poisson Denoiser (v4)."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    X = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = X.shape

    A, B = split_molecules_binomial(X, p=mcv_split_p, seed=seed)
    if 0.0 < mse_eval_thin_q < 1.0:
        B_mse_np, _ = split_molecules_binomial(B, p=mse_eval_thin_q, seed=seed + 101)
    else:
        B_mse_np = B

    a_sum = float(A.sum())
    b_sum = float(B.sum())
    scale_ab = b_sum / max(a_sum, 1e-12)

    A_t = torch.from_numpy(A).to(dev)
    B_t = torch.from_numpy(B).to(dev)
    B_mse_t = torch.from_numpy(B_mse_np).to(dev) if B_mse_np is not B else B_t

    lib_A = A_t.sum(dim=1, keepdim=True)
    lib_A_safe = lib_A.clamp_min(1.0)
    P_raw_A = A_t / lib_A_safe

    lib_B = B_t.sum(dim=1, keepdim=True)
    P_raw_B = B_t / lib_B.clamp_min(1.0)

    lib_Bm = B_mse_t.sum(dim=1, keepdim=True)
    P_raw_Bm = B_mse_t / lib_Bm.clamp_min(1.0)
    B_log10k = torch.log1p(P_raw_Bm * 10000.0)

    B_nz = B_t > 0
    B_log_B = torch.where(B_nz, B_t * torch.log(B_t + 1e-6), torch.zeros_like(B_t))
    gene_freq_A = (A_t.sum(dim=0, keepdim=True) + 1e-3) / (a_sum + 1e-3 * n_genes)

    @torch.no_grad()
    def eval_q_gpu(q_A: torch.Tensor) -> tuple[float, float]:
        q_c = q_A.clamp_min(0.0)
        rs = q_c.sum(dim=1, keepdim=True)
        p_hat = torch.where(rs > 0, q_c / rs.clamp_min(1e-12), torch.zeros_like(q_c))
        mse = float(F.mse_loss(torch.log1p(p_hat * 10000.0), B_log10k).item())
        mu_sc = (p_hat * lib_A) * scale_ab
        log_mu = torch.log(mu_sc + 1e-6)
        dev_val = float((2.0 * (B_log_B - B_t * log_mu - (B_t - mu_sc))).mean().item())
        return mse, dev_val

    base_mse, base_dev = eval_q_gpu(P_raw_A)

    best_mse_val = math.inf
    best_mse_cfg = None
    best_q_mse = None

    best_lin_dev = math.inf
    best_lin_cfg = None
    best_q_lin = None

    emb_cache: dict = {}
    with torch.no_grad():
        for k_nn, dec, g_sp in graph_grid:
            P_csr = _build_markov_operator_v4(
                A, n_pcs=80, n_neighbors=k_nn, decay=dec, graph_space=g_sp, seed=seed, emb_cache=emb_cache, dev=dev
            )
            P_sp = _csr_to_torch_sparse(P_csr, dev)

            # 1) Linear probability polynomial head (Poisson-Deviance optimal)
            Y0_lin = _fwd_t(P_raw_A, "linear")
            YB_lin = _fwd_t(P_raw_B, "linear")
            basis_lin = [Y0_lin]
            cur = Y0_lin
            for _ in range(max_t):
                cur = torch.sparse.mm(P_sp, cur)
                basis_lin.append(cur)
            w_lin = _solve_nnls_poly_gpu(basis_lin, YB_lin, ridge=1e-4, sum_to_one=True)
            Y_hat_lin = torch.zeros_like(Y0_lin)
            for wt, bt in zip(w_lin, basis_lin):
                if wt > 0:
                    Y_hat_lin.add_(bt, alpha=float(wt))
            P_hat_lin = _inv_t(Y_hat_lin, "linear")
            rp = P_hat_lin.sum(dim=1, keepdim=True)
            P_norm_lin = torch.where(rp > 0, P_hat_lin / rp.clamp_min(1e-12), gene_freq_A)
            for eps_s in eps_grid:
                q_s = (1.0 - eps_s) * P_norm_lin + eps_s * gene_freq_A if eps_s > 0 else P_norm_lin
                _, dv = eval_q_gpu(q_s)
                if dv < best_lin_dev:
                    best_lin_dev = dv
                    best_lin_cfg = {"k": k_nn, "decay": dec, "graph_space": g_sp, "mode": "linear", "eps": eps_s, "w": w_lin.tolist()}
                    best_q_lin = q_s.clone()

            # 2) Variance-stabilized polynomial heads (MSE optimal: sqrt & log10k)
            for mode in ("sqrt", "log10k"):
                Y0_vs = _fwd_t(P_raw_A, mode)
                YB_vs = _fwd_t(P_raw_Bm, mode)
                basis_vs = [Y0_vs]
                cur = Y0_vs
                for _ in range(max_t):
                    cur = torch.sparse.mm(P_sp, cur)
                    basis_vs.append(cur)
                w_vs = _solve_nnls_poly_gpu(basis_vs, YB_vs, ridge=1e-4, sum_to_one=False)
                Y_hat_vs = torch.zeros_like(Y0_vs)
                for wt, bt in zip(w_vs, basis_vs):
                    if wt > 0:
                        Y_hat_vs.add_(bt, alpha=float(wt))
                P_hat_vs = _inv_t(Y_hat_vs, mode)
                rp = P_hat_vs.sum(dim=1, keepdim=True)
                P_norm_vs = torch.where(rp > 0, P_hat_vs / rp.clamp_min(1e-12), gene_freq_A)
                for eps_s in (0.0, 0.0005):
                    q_s = (1.0 - eps_s) * P_norm_vs + eps_s * gene_freq_A if eps_s > 0 else P_norm_vs
                    mv, _ = eval_q_gpu(q_s)
                    if mv < best_mse_val:
                        best_mse_val = mv
                        best_mse_cfg = {"k": k_nn, "decay": dec, "graph_space": g_sp, "mode": mode, "eps": eps_s, "w": w_vs.tolist()}
                        best_q_mse = q_s.clone()
                del basis_vs, Y0_vs, YB_vs, Y_hat_vs, P_hat_vs, P_norm_vs
            del basis_lin, Y0_lin, YB_lin, Y_hat_lin, P_hat_lin, P_norm_lin, P_sp
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    # 3) Low-Rank Softmax-Poisson head -> blend into Poisson-optimal head strictly by MCV Deviance
    mu_lr_A_np = fit_lowrank_softmax_poisson(A, rank=lr_rank, weight_decay=lr_wd, n_steps=250, seed=seed, device=str(dev))
    with torch.no_grad():
        q_lr_A = torch.from_numpy(mu_lr_A_np).to(dev) / lib_A_safe
        q_lr_A = q_lr_A / q_lr_A.sum(dim=1, keepdim=True).clamp_min(1e-12)
        best_pois_dev = best_lin_dev
        best_lr_beta = 0.0
        best_q_pois = best_q_lin
        for beta in (0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0):
            q_cand = (1.0 - beta) * best_q_lin + beta * q_lr_A
            _, dv = eval_q_gpu(q_cand)
            if dv < best_pois_dev:
                best_pois_dev = dv
                best_lr_beta = beta
                best_q_pois = q_cand

        # Compute exact MCV improvement spans for dynamic-range-balanced 50/50 Pareto fusion
        mse_span = max(base_mse - best_mse_val, 1e-6)
        dev_span = max(base_dev - best_pois_dev, 1e-6)

        def op_score(mse_v: float, dev_v: float) -> float:
            s_m = (base_mse - mse_v) / mse_span
            s_d = (base_dev - dev_v) / dev_span
            return 0.5 * s_m + 0.5 * s_d

        best_pareto_score = -1e9
        best_fuse_cfg = {"kind": "arith", "alpha": 0.5}
        best_mcv_metrics = {}
        for alpha in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            # Arithmetic fusion between MSE-optimal and Poisson-optimal heads
            q_ar = (1.0 - alpha) * best_q_mse + alpha * best_q_pois
            m1, d1 = eval_q_gpu(q_ar)
            sc1 = op_score(m1, d1)
            if sc1 > best_pareto_score:
                best_pareto_score = sc1
                best_fuse_cfg = {"kind": "arith", "alpha": alpha}
                best_mcv_metrics = {"mse": m1, "dev": d1, "op_score": sc1}

            # Soft-geometric fusion (preserves sparsity & concave MSE while injecting Poisson floor!)
            if 0.0 < alpha < 1.0:
                q_g = torch.pow(best_q_mse.clamp_min(1e-9), 1.0 - alpha) * torch.pow(best_q_pois.clamp_min(1e-9), alpha)
                q_g = q_g / q_g.sum(dim=1, keepdim=True).clamp_min(1e-12)
                m2, d2 = eval_q_gpu(q_g)
                sc2 = op_score(m2, d2)
                if sc2 > best_pareto_score:
                    best_pareto_score = sc2
                    best_fuse_cfg = {"kind": "geo", "alpha": alpha}
                    best_mcv_metrics = {"mse": m2, "dev": d2, "op_score": sc2}

    # 4) Refit selected components cleanly on FULL training counts X
    X_t = torch.from_numpy(X).to(dev)
    lib_X = X_t.sum(dim=1, keepdim=True)
    lib_X_safe = lib_X.clamp_min(1.0)
    P_raw_X = X_t / lib_X_safe
    total_X = float(X.sum())
    gene_freq_X = (X_t.sum(dim=0, keepdim=True) + 1e-3) / (total_X + 1e-3 * n_genes)

    emb_cache_X: dict = {}
    def _run_spectral_full(cfg: dict) -> torch.Tensor:
        with torch.no_grad():
            P_csr_X = _build_markov_operator_v4(
                X, n_pcs=80, n_neighbors=cfg["k"], decay=cfg["decay"], graph_space=cfg["graph_space"], seed=seed, emb_cache=emb_cache_X, dev=dev
            )
            P_sp_X = _csr_to_torch_sparse(P_csr_X, dev)
            Y0 = _fwd_t(P_raw_X, cfg["mode"])
            Y_hat = torch.zeros_like(Y0)
            cur = Y0
            for idx, wt in enumerate(cfg["w"]):
                if idx > 0:
                    cur = torch.sparse.mm(P_sp_X, cur)
                if wt > 0:
                    Y_hat.add_(cur, alpha=float(wt))
            P_hat = _inv_t(Y_hat, cfg["mode"])
            rp = P_hat.sum(dim=1, keepdim=True)
            P_norm = torch.where(rp > 0, P_hat / rp.clamp_min(1e-12), gene_freq_X)
            eps_s = cfg["eps"]
            return (1.0 - eps_s) * P_norm + eps_s * gene_freq_X if eps_s > 0 else P_norm

    alpha = best_fuse_cfg["alpha"]
    q_mse_X = _run_spectral_full(best_mse_cfg) if alpha < 1.0 else None

    if alpha > 0.0:
        q_lin_X = _run_spectral_full(best_lin_cfg) if best_lr_beta < 1.0 else None
        if best_lr_beta > 0.0:
            mu_lr_X_np = fit_lowrank_softmax_poisson(X, rank=lr_rank, weight_decay=lr_wd, n_steps=250, seed=seed, device=str(dev))
            with torch.no_grad():
                q_lr_X = torch.from_numpy(mu_lr_X_np).to(dev) / lib_X_safe
                q_lr_X = q_lr_X / q_lr_X.sum(dim=1, keepdim=True).clamp_min(1e-12)
            q_pois_X = q_lr_X if best_lr_beta >= 1.0 else ((1.0 - best_lr_beta) * q_lin_X + best_lr_beta * q_lr_X)
        else:
            q_pois_X = q_lin_X
    else:
        q_pois_X = None

    with torch.no_grad():
        if alpha <= 0.0:
            q_final = q_mse_X
        elif alpha >= 1.0:
            q_final = q_pois_X
        elif best_fuse_cfg["kind"] == "arith":
            q_final = (1.0 - alpha) * q_mse_X + alpha * q_pois_X
        else:
            q_final = torch.pow(q_mse_X.clamp_min(1e-9), 1.0 - alpha) * torch.pow(q_pois_X.clamp_min(1e-9), alpha)
            q_final = q_final / q_final.sum(dim=1, keepdim=True).clamp_min(1e-12)

        final_t = (q_final * lib_X).clamp_min(0.0)
        f_sum = float(final_t.sum().item())
        if f_sum > 0:
            final_t *= float(total_X / f_sum)
        final = final_t.cpu().numpy().astype(np.float32)

    return DualGeometryMCVResult(
        denoised=final,
        selected_config={
            "mse_head": best_mse_cfg,
            "lin_head": best_lin_cfg,
            "pois_lr_beta": best_lr_beta,
            "pareto_fusion": best_fuse_cfg,
            "mcv_split_p": mcv_split_p,
            "mse_eval_thin_q": mse_eval_thin_q,
        },
        summary_mcv={
            "base_mse": round(base_mse, 5),
            "base_dev": round(base_dev, 5),
            "best_mse_head": round(best_mse_val, 5),
            "best_pois_head": round(best_pois_dev, 5),
            "fused_mcv": {k: round(v, 5) for k, v in best_mcv_metrics.items()},
        },
    )
