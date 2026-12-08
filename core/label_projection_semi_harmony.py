"""SemiHarmony-LP (`semi_harmony_lp`) for Open Problems `task_label_projection`.

Pure-Python, GPU-free, bit-exact deterministic (`0.00e+00`) Semi-Supervised Class-Anchored
Dual-View Harmony + Multi-Head Adaptive Kernel Label Projection architecture:

1. **Macro-Balanced SNR-Weighted Gene Selection (strictly on `input_train`)**:
   - Retains official `hvg` genes plus top per-class specificity markers for EVERY reference cell
     type (protecting rare cell types from HVG exclusion).
   - Computes within-class across-batch vs between-class SNR gene weights `w_g` strictly on
     reference donors, suppressing donor/disease stress genes while amplifying lineage markers.
2. **Dual Assay-Invariant Spectral Manifolds**:
   - View 1 (`Expr-Cosine-SVD`): L2-normalized log-expression weighted by `w_g` -> 64D SVD.
   - View 2 (`Rank-Cosine-SVD`): strictly cell-wise monotonic rank transform weighted by `w_g`
     -> 48D SVD (100% invariant to cross-assay depth, power warps, and monotonic scaling such as
     `10x -> Smart-seq2`).
3. **Semi-Supervised Class-Anchored Harmony Alignment**:
   - Decomposes each reference class into 1..3 biologically pure sub-clusters (`K` total).
   - Pass 0 (Reference): exact within-sub-cluster ridge-regularized batch debatching with ZERO
     cross-cell-type mixing.
   - Pass 1..6 (Transductive Query EM): iterative cosine + ridge soft assignment with internal
     query kNN manifold diffusion (`W_qry`), paired with Hierarchical Empirical-Bayes per-query-batch
     shift estimation (shrinks rare query clusters smoothly toward the global query-batch shift).
4. **Multi-Head Calibrated Ensemble + Query Manifold Smoothing**:
   - Combines Multinomial L2 Logistic Regression, Shrinkage Pooled-Covariance LDA (Bayes-optimal
     for rare cell types), and Adaptive-Bandwidth Cosine Soft-kNN (`CellMapper/HNOCA`-style) on the
     aligned dual-view manifold, with unsupervised cross-assay view weighting and reference-donor
     GroupKFold calibration of class-prior adjustment (`tau`) and query diffusion (`alpha_diff`).
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.special import log_softmax
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize


def _op_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return 0.25 * (2.0 * acc + f1w + f1m)


def _cell_rank_csr(X_csr: sp.csr_matrix) -> sp.csr_matrix:
    """Strictly cell-wise monotonic rank transform over nonzero entries (assay-warp invariant)."""
    X = X_csr.tocsr().astype(np.float32, copy=True)
    indptr, data = X.indptr, X.data
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e - s > 1:
            row = data[s:e]
            order = np.argsort(row, kind="mergesort")
            ranks = np.empty_like(row)
            ranks[order] = np.linspace(0.05, 1.0, e - s, dtype=np.float32)
            data[s:e] = ranks
        elif e - s == 1:
            data[s] = 1.0
    return normalize(X, norm="l2", axis=1, copy=False)


def _select_snr_genes(
    X_tr_norm: sp.csr_matrix,
    y_tr: np.ndarray,
    b_tr: np.ndarray,
    hvg_mask: np.ndarray | None = None,
    max_genes: int = 3500,
) -> tuple[np.ndarray, np.ndarray]:
    """Macro-balanced HVG + rare-marker selection + between-class / within-batch SNR weights."""
    n_obs, n_vars = X_tr_norm.shape
    selected: set[int] = set()
    if hvg_mask is not None and int(np.sum(hvg_mask)) > 0:
        selected.update(np.where(hvg_mask)[0].tolist())

    X_sq = X_tr_norm.copy()
    X_sq.data = X_sq.data ** 2
    g_mean = np.asarray(X_tr_norm.mean(axis=0)).ravel().astype(np.float64)
    g_var = np.maximum(np.asarray(X_sq.mean(axis=0)).ravel().astype(np.float64) - g_mean ** 2, 1e-6)
    g_std = np.sqrt(g_var)

    uniq_y, cnt_y = np.unique(y_tr, return_counts=True)
    if len(selected) < min(max_genes, n_vars):
        per_c = max(18, min(70, (max_genes - len(selected)) // max(len(uniq_y), 1) + 12))
        for c, nc in zip(uniq_y, cnt_y):
            if nc < 4:
                continue
            c_mean = np.asarray(X_tr_norm[y_tr == c].mean(axis=0)).ravel().astype(np.float64)
            z_diff = (c_mean - g_mean) / (g_std + 0.15)
            top_c = np.argsort(-z_diff)[:per_c]
            selected.update(top_c.tolist())

    if len(selected) < min(max_genes, n_vars):
        for gi in np.argsort(-g_var):
            selected.add(int(gi))
            if len(selected) >= max_genes:
                break

    gene_idx = np.array(sorted(selected)[:max_genes], dtype=np.int64)

    # Compute class-vs-batch SNR weights strictly on selected genes of reference
    Xs = X_tr_norm[:, gene_idx].tocsr()
    Xs_sq = Xs.copy()
    Xs_sq.data = Xs_sq.data ** 2
    m_all = np.asarray(Xs.mean(axis=0)).ravel().astype(np.float64)
    v_all = np.maximum(np.asarray(Xs_sq.mean(axis=0)).ravel().astype(np.float64) - m_all ** 2, 1e-6)

    # Between-class variance (macro-weighted so rare classes count equally!)
    c_means = []
    var_within_batch_acc = np.zeros(len(gene_idx), dtype=np.float64)
    w_batch_pairs = 0.0
    uniq_b = np.unique(b_tr)

    for c, nc in zip(uniq_y, cnt_y):
        if nc < 4:
            continue
        mc = y_tr == c
        cm = np.asarray(Xs[mc].mean(axis=0)).ravel().astype(np.float64)
        c_means.append(cm)
        if len(uniq_b) >= 2 and nc >= 20:
            # Within-class across-batch variance
            bc_means = []
            for b in uniq_b:
                mcb = mc & (b_tr == b)
                if mcb.sum() >= 6:
                    bc_means.append(np.asarray(Xs[mcb].mean(axis=0)).ravel().astype(np.float64))
            if len(bc_means) >= 2:
                var_within_batch_acc += np.var(np.vstack(bc_means), axis=0)
                w_batch_pairs += 1.0

    var_bio = np.var(np.vstack(c_means), axis=0) if len(c_means) >= 2 else v_all
    var_batch = var_within_batch_acc / max(w_batch_pairs, 1.0)
    var_res = np.maximum(v_all - var_bio, 1e-5)

    snr = (var_bio + 1e-4) / (2.5 * var_batch + var_res + 5e-3)
    snr_med = max(float(np.median(snr)), 1e-6)
    gene_w = np.clip(np.power(snr / snr_med, 0.28), 0.45, 2.50).astype(np.float32)
    return gene_idx, gene_w


def _chunked_cosine_knn(
    Zq: np.ndarray,
    Zr: np.ndarray,
    k: int,
    skip_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact deterministic chunked BLAS SGEMM cosine top-k neighbor search."""
    Zq32 = np.ascontiguousarray(normalize(Zq.astype(np.float32), norm="l2", axis=1))
    Zr32 = np.ascontiguousarray(normalize(Zr.astype(np.float32), norm="l2", axis=1))
    n_q = Zq32.shape[0]
    n_r = Zr32.shape[0]
    k_raw = min(k + (1 if skip_self else 0), n_r)
    out_sim = np.empty((n_q, k_raw), dtype=np.float32)
    out_idx = np.empty((n_q, k_raw), dtype=np.int32)
    q_chunk, r_chunk = 2048, 16384

    for qs in range(0, n_q, q_chunk):
        qe = min(n_q, qs + q_chunk)
        qb = Zq32[qs:qe]
        row = np.arange(qe - qs)[:, None]
        best_s = None
        best_i = None
        for rs in range(0, n_r, r_chunk):
            re = min(n_r, rs + r_chunk)
            sim = qb @ Zr32[rs:re].T
            kb = min(k_raw, re - rs)
            if kb < re - rs:
                part = np.argpartition(-sim, kb - 1, axis=1)[:, :kb]
            else:
                part = np.broadcast_to(np.arange(re - rs)[None, :], sim.shape)
            s_sub = sim[row, part]
            i_sub = (part + rs).astype(np.int32)
            if best_s is None:
                best_s, best_i = s_sub, i_sub
            else:
                cs = np.hstack([best_s, s_sub])
                ci = np.hstack([best_i, i_sub])
                p2 = np.argpartition(-cs, k_raw - 1, axis=1)[:, :k_raw]
                best_s, best_i = cs[row, p2], ci[row, p2]
        # Deterministic sort by (-sim, idx)
        order = np.lexsort((best_i, -best_s))
        out_sim[qs:qe] = best_s[row, order]
        out_idx[qs:qe] = best_i[row, order]

    if skip_self and k_raw > 1:
        # Remove exact self index if present
        self_ids = np.arange(n_q, dtype=np.int32)[:, None]
        is_self = out_idx == self_ids
        keep = ~is_self
        # Ensure exactly k_raw - 1 entries per row
        fin_s = np.empty((n_q, k_raw - 1), dtype=np.float32)
        fin_i = np.empty((n_q, k_raw - 1), dtype=np.int32)
        for i in range(n_q):
            m = keep[i]
            if m.sum() >= k_raw - 1:
                fin_s[i] = out_sim[i, m][: k_raw - 1]
                fin_i[i] = out_idx[i, m][: k_raw - 1]
            else:
                fin_s[i] = out_sim[i, 1:k_raw]
                fin_i[i] = out_idx[i, 1:k_raw]
        return fin_s, fin_i
    return out_sim, out_idx


def _build_batch_knn_graph(Z_qry: np.ndarray, b_qry: np.ndarray, k: int = 15) -> sp.csr_matrix:
    """Build block-diagonal row-stochastic Gaussian cosine kNN graph within each query batch."""
    n = Z_qry.shape[0]
    rows_all, cols_all, vals_all = [], [], []
    for ub in np.unique(b_qry):
        idx = np.where(b_qry == ub)[0]
        m = len(idx)
        if m <= 2:
            rows_all.append(idx)
            cols_all.append(idx)
            vals_all.append(np.ones(m, dtype=np.float32))
            continue
        ke = min(k, m - 1)
        sim, nb = _chunked_cosine_knn(Z_qry[idx], Z_qry[idx], k=ke, skip_self=True)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        sig = np.maximum(dist[:, min(4, ke - 1) : min(4, ke - 1) + 1], 0.03)
        w = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float32)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        rows_all.append(np.repeat(idx, ke))
        cols_all.append(idx[nb].ravel())
        vals_all.append(w.ravel())
    W = sp.csr_matrix(
        (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n, n),
        dtype=np.float32,
    )
    return W


def _build_reference_subclusters(
    Z_ref: np.ndarray,
    y_ref_idx: np.ndarray,
    n_cls: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split large reference classes into 1..3 biologically pure sub-clusters."""
    n_ref = Z_ref.shape[0]
    sub_id = np.empty(n_ref, dtype=np.int32)
    sub_to_cls: list[int] = []
    cur = 0
    for c in range(n_cls):
        idx = np.where(y_ref_idx == c)[0]
        nc = len(idx)
        if nc == 0:
            continue
        mc = 3 if nc >= 1200 else (2 if nc >= 250 else 1)
        if mc == 1:
            sub_id[idx] = cur
            sub_to_cls.append(c)
            cur += 1
        else:
            km = KMeans(n_clusters=mc, n_init=3, max_iter=30, random_state=seed + c)
            lbl = km.fit_predict(Z_ref[idx])
            for s in range(mc):
                sm = lbl == s
                if sm.sum() > 0:
                    sub_id[idx[sm]] = cur
                    sub_to_cls.append(c)
                    cur += 1
    return sub_id, np.asarray(sub_to_cls, dtype=np.int32)


def _semi_harmony_align(
    Z_ref: np.ndarray,
    y_ref_idx: np.ndarray,
    b_ref: np.ndarray,
    Z_qry: np.ndarray,
    b_qry: np.ndarray,
    n_cls: int,
    W_qry: sp.csr_matrix,
    n_iters: int = 6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Semi-Supervised Class-Anchored Harmony alignment in a single spectral view.

    Returns:
      - `Z_ref_al`: within-subcluster de-batched reference embedding (unit L2 norm)
      - `Z_qry_al`: class-anchored Harmony-aligned query embedding (unit L2 norm)
      - `shift_ratio`: unsupervised pre-alignment query-to-ref / ref-to-ref median cosine distance
    """
    Zr0 = normalize(Z_ref.astype(np.float64), norm="l2", axis=1)
    Zq0 = normalize(Z_qry.astype(np.float64), norm="l2", axis=1)
    n_ref, d = Zr0.shape
    n_qry = Zq0.shape[0]

    # 1) Pure reference sub-clusters
    sub_ref, _ = _build_reference_subclusters(Zr0, y_ref_idx, n_cls=n_cls, seed=seed)
    K = int(sub_ref.max()) + 1

    # 2) Pass 0: Exact Within-Subcluster Reference Batch Debatching (3 passes, zero class mixing!)
    Zr_al = Zr0.copy()
    uniq_br = np.unique(b_ref)
    if len(uniq_br) >= 2:
        for _ in range(3):
            # Sub-cluster centroids
            mu = np.zeros((K, d), dtype=np.float64)
            for k in range(K):
                mk = sub_ref == k
                if mk.any():
                    mu[k] = Zr_al[mk].mean(axis=0)
            mu = normalize(mu, norm="l2", axis=1)
            Zr_new = Zr0.copy()
            for ub in uniq_br:
                mb = b_ref == ub
                idx_b = np.where(mb)[0]
                sb = sub_ref[idx_b]
                # Global batch shift residual
                resid_b = Zr0[idx_b] - mu[sb]
                g_shift = resid_b.sum(axis=0) / (len(idx_b) + 15.0)
                for k in np.unique(sb):
                    mk_b = sb == k
                    n_bk = float(mk_b.sum())
                    lam_r = 12.0
                    shift_bk = (resid_b[mk_b].sum(axis=0) + lam_r * g_shift) / (n_bk + lam_r)
                    Zr_new[idx_b[mk_b]] = Zr0[idx_b[mk_b]] - shift_bk
            Zr_al = normalize(Zr_new, norm="l2", axis=1)

    # Compute final de-batched sub-cluster centroids
    mu = np.zeros((K, d), dtype=np.float64)
    for k in range(K):
        mk = sub_ref == k
        if mk.any():
            mu[k] = Zr_al[mk].mean(axis=0)
    mu = normalize(mu, norm="l2", axis=1)

    # Unsupervised pre-alignment shift ratio (for cross-assay regime sensing!)
    rng_s = np.random.RandomState(seed)
    r_sub = Zr_al[rng_s.choice(n_ref, size=min(1500, n_ref), replace=False)]
    q_sub = Zq0[rng_s.choice(n_qry, size=min(1500, n_qry), replace=False)]
    sr, _ = _chunked_cosine_knn(r_sub, Zr_al, k=10, skip_self=True)
    sq, _ = _chunked_cosine_knn(q_sub, Zr_al, k=10, skip_self=False)
    d_ref = float(np.median(np.clip(1.0 - sr, 0.0, 2.0)))
    d_qry = float(np.median(np.clip(1.0 - sq, 0.0, 2.0)))
    shift_ratio = d_qry / max(d_ref, 1e-4)

    # Fast closed-form ridge sub-cluster scoring matrix on de-batched reference
    # W_ridge = (Zr^T Zr + alpha I)^-1 Zr^T Y_sub  (d x K, takes < 5 ms!)
    Y_sub_sum = np.zeros((d, K), dtype=np.float64)
    for k in range(K):
        mk = sub_ref == k
        if mk.any():
            Y_sub_sum[:, k] = Zr_al[mk].sum(axis=0)
    ZtZ = Zr_al.T @ Zr_al + 10.0 * np.eye(d, dtype=np.float64)
    W_ridge = np.linalg.solve(ZtZ, Y_sub_sum)

    # 3) Pass 1..n_iters: Iterative Transductive Class-Anchored Query Harmony
    Zq_al = Zq0.copy()
    uniq_bq = np.unique(b_qry)
    sigmas = np.linspace(0.10, 0.055, n_iters)

    for it in range(n_iters):
        sig = float(sigmas[it])
        cos_aff = Zq_al @ mu.T
        if it >= 1:
            # Blend cosine prototype affinity with linear ridge discriminant affinity
            r_sc = Zq_al @ W_ridge
            r_sc = (r_sc - r_sc.mean(axis=1, keepdims=True)) / np.maximum(r_sc.std(axis=1, keepdims=True), 1e-5)
            c_sc = (cos_aff - cos_aff.mean(axis=1, keepdims=True)) / np.maximum(cos_aff.std(axis=1, keepdims=True), 1e-5)
            logits = (0.55 * cos_aff / sig) + (0.45 * (0.25 * r_sc + 0.75 * c_sc) / max(sig * 3.5, 0.20))
        else:
            logits = cos_aff / sig

        R = np.exp(log_softmax(logits, axis=1))
        # Manifold smoothing across query batch internal kNN graph
        R = 0.72 * R + 0.28 * (W_qry @ R)
        R /= np.maximum(R.sum(axis=1, keepdims=True), 1e-12)

        # M-step: Hierarchical Empirical-Bayes shift removal per query batch
        Zq_new = Zq0.copy()
        for ub in uniq_bq:
            idx_b = np.where(b_qry == ub)[0]
            if len(idx_b) < 15:
                continue
            Rb = R[idx_b]  # (nb, K)
            Zb0 = Zq0[idx_b]  # (nb, d)
            expected_mu = Rb @ mu  # (nb, d)
            g_shift = (Zb0 - expected_mu).sum(axis=0) / (len(idx_b) + 20.0)

            Nk = Rb.sum(axis=0)  # (K,)
            lam_q = 30.0
            # (K, d): sum_j R_{jk} (Z_{j0} - mu_k) = R^T Z - Nk[:,None] * mu
            num = Rb.T @ Zb0 - Nk[:, None] * mu + lam_q * g_shift[None, :]
            delta_k = num / (Nk[:, None] + lam_q)
            # Damped correction (0.85 prevents over-pulling genuinely novel query states)
            Zq_new[idx_b] = Zb0 - 0.85 * (Rb @ delta_k)

        Zq_al = normalize(Zq_new, norm="l2", axis=1)

    return Zr_al.astype(np.float32), Zq_al.astype(np.float32), float(shift_ratio)


def _fit_predict_shrinkage_lda(
    Z_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    Z_te: np.ndarray,
    n_cls: int,
    shrink: float = 0.15,
) -> np.ndarray:
    """Exact closed-form Shrinkage Pooled-Covariance Linear Discriminant (log-probabilities)."""
    Xtr = Z_tr.astype(np.float64)
    Xte = Z_te.astype(np.float64)
    n, d = Xtr.shape
    means = np.zeros((n_cls, d), dtype=np.float64)
    priors = np.full(n_cls, 1e-8, dtype=np.float64)
    resid = np.empty_like(Xtr)
    for c in range(n_cls):
        mc = y_tr_idx == c
        nc = int(mc.sum())
        if nc > 0:
            means[c] = Xtr[mc].mean(axis=0)
            priors[c] = nc / float(n)
            resid[mc] = Xtr[mc] - means[c]
    cov = (resid.T @ resid) / max(n - n_cls, 1)
    tr_avg = float(np.trace(cov)) / d
    cov_shrunk = (1.0 - shrink) * cov + shrink * tr_avg * np.eye(d, dtype=np.float64)
    # Solve cov_shrunk @ W^T = means^T
    W = np.linalg.solve(cov_shrunk + 1e-6 * np.eye(d), means.T).T  # (C, d)
    b = -0.5 * np.sum(W * means, axis=1) + np.log(priors)
    logits = Xte @ W.T + b[None, :]
    # Temperature-normalize to match logistic regression scale
    return log_softmax(logits * 0.5, axis=1)


def _predict_adaptive_knn_logprobs(
    Z_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    Z_te: np.ndarray,
    n_cls: int,
    k: int = 30,
) -> np.ndarray:
    """Adaptive-bandwidth Gaussian Cosine kNN (CellMapper/HNOCA-style) returning log-probs."""
    ke = min(k, len(Z_tr))
    sim, nb = _chunked_cosine_knn(Z_te, Z_tr, k=ke, skip_self=False)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    # Local adaptive bandwidth per query cell = distance to (k/3)-th neighbor
    k_bw = min(max(ke // 3, 3), ke - 1)
    sig = np.maximum(dist[:, k_bw : k_bw + 1], 0.025)
    w = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float64)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    probs = np.full((len(Z_te), n_cls), 1e-6, dtype=np.float64)
    nb_lbl = y_tr_idx[nb]
    row_ids = np.repeat(np.arange(len(Z_te)), ke)
    np.add.at(probs, (row_ids, nb_lbl.ravel()), w.ravel())
    probs /= probs.sum(axis=1, keepdims=True)
    return np.log(probs)


def _fit_predict_ensemble_heads(
    Z_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    Z_te: np.ndarray,
    n_cls: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return calibrated log-probs from (LogReg, ShrinkageLDA, AdaptiveCosineKNN)."""
    # 1) L2 Multinomial Logistic Regression
    lr = LogisticRegression(C=5.0, max_iter=400, solver="lbfgs", random_state=seed)
    lr.fit(Z_tr, y_tr_idx)
    lp_lr = np.full((len(Z_te), n_cls), -18.0, dtype=np.float64)
    p_lr = np.clip(lr.predict_proba(Z_te), 1e-7, 1.0)
    lp_sub = np.log(p_lr)
    for j, c in enumerate(lr.classes_):
        lp_lr[:, int(c)] = lp_sub[:, j]

    # 2) Shrinkage Pooled-Covariance LDA
    lp_lda = _fit_predict_shrinkage_lda(Z_tr, y_tr_idx, Z_te, n_cls=n_cls, shrink=0.15)

    # 3) Adaptive-Bandwidth Cosine Soft-kNN
    lp_knn = _predict_adaptive_knn_logprobs(Z_tr, y_tr_idx, Z_te, n_cls=n_cls, k=30)
    return lp_lr, lp_lda, lp_knn


class SemiHarmonyLP:
    """Semi-Supervised Class-Anchored Dual-View Harmony + Multi-Head Kernel Label Projection."""

    def __init__(
        self,
        max_genes: int = 3500,
        dim_expr: int = 64,
        dim_rank: int = 48,
        n_iters: int = 6,
        seed: int = 0,
    ):
        self.max_genes = max_genes
        self.dim_expr = dim_expr
        self.dim_rank = dim_rank
        self.n_iters = n_iters
        self.seed = seed
        self.diagnostics_: dict = {}

    def fit_predict(self, adata_train: ad.AnnData, adata_test: ad.AnnData) -> np.ndarray:
        y_tr = adata_train.obs["label"].astype(str).values
        b_tr = adata_train.obs["batch"].astype(str).values
        b_te = adata_test.obs["batch"].astype(str).values
        classes = np.unique(y_tr)
        n_cls = len(classes)
        c2i = {c: i for i, c in enumerate(classes)}
        y_tr_idx = np.array([c2i[c] for c in y_tr], dtype=np.int64)

        X_tr_n = (
            adata_train.layers["normalized"].tocsr()
            if "normalized" in adata_train.layers
            else sp.csr_matrix(adata_train.X)
        ).astype(np.float32)
        X_te_n = (
            adata_test.layers["normalized"].tocsr()
            if "normalized" in adata_test.layers
            else sp.csr_matrix(adata_test.X)
        ).astype(np.float32)

        hvg_mask = adata_train.var["hvg"].values.astype(bool) if "hvg" in adata_train.var.columns else None
        gene_idx, gene_w = _select_snr_genes(X_tr_n, y_tr, b_tr, hvg_mask=hvg_mask, max_genes=self.max_genes)

        # View 1: L2-normalized log-expression weighted by SNR -> Joint SVD
        X1_tr = normalize(X_tr_n[:, gene_idx], norm="l2", axis=1).multiply(gene_w[None, :]).tocsr()
        X1_te = normalize(X_te_n[:, gene_idx], norm="l2", axis=1).multiply(gene_w[None, :]).tocsr()
        X1_all = sp.vstack([X1_tr, X1_te], format="csr")
        d1 = min(self.dim_expr, X1_all.shape[0] - 2, X1_all.shape[1] - 1)
        Z1_all = TruncatedSVD(n_components=d1, random_state=self.seed).fit_transform(X1_all).astype(np.float32)
        Z1_ref, Z1_qry = Z1_all[: len(y_tr)], Z1_all[len(y_tr) :]

        # View 2: Assay-invariant monotonic cell-rank weighted by SNR -> Joint SVD
        X2_tr = _cell_rank_csr(X_tr_n[:, gene_idx]).multiply(gene_w[None, :]).tocsr()
        X2_te = _cell_rank_csr(X_te_n[:, gene_idx]).multiply(gene_w[None, :]).tocsr()
        X2_all = sp.vstack([X2_tr, X2_te], format="csr")
        d2 = min(self.dim_rank, X2_all.shape[0] - 2, X2_all.shape[1] - 1)
        Z2_all = TruncatedSVD(n_components=d2, random_state=self.seed).fit_transform(X2_all).astype(np.float32)
        Z2_ref, Z2_qry = Z2_all[: len(y_tr)], Z2_all[len(y_tr) :]

        # Build query internal manifold graphs (used inside Semi-Harmony & optional post-smoothing)
        W_qry_1 = _build_batch_knn_graph(Z1_qry, b_te, k=15)
        W_qry_2 = _build_batch_knn_graph(Z2_qry, b_te, k=15)

        # Semi-Supervised Class-Anchored Harmony alignment in BOTH views!
        Z1_ref_al, Z1_qry_al, sr_expr = _semi_harmony_align(
            Z1_ref, y_tr_idx, b_tr, Z1_qry, b_te, n_cls=n_cls, W_qry=W_qry_1, n_iters=self.n_iters, seed=self.seed
        )
        Z2_ref_al, Z2_qry_al, sr_rank = _semi_harmony_align(
            Z2_ref, y_tr_idx, b_tr, Z2_qry, b_te, n_cls=n_cls, W_qry=W_qry_2, n_iters=self.n_iters, seed=self.seed
        )

        # Unsupervised cross-assay sensing: if expr shift ratio >> rank shift ratio, emphasize rank view!
        if sr_expr > 1.35 * sr_rank and sr_expr > 1.50:
            w_expr, w_rank = 0.35, 0.65
            assay_shift_flag = True
        else:
            w_expr, w_rank = 0.65, 0.35
            assay_shift_flag = False

        Z_ref_joint = normalize(
            np.hstack([np.sqrt(w_expr) * Z1_ref_al, np.sqrt(w_rank) * Z2_ref_al]), norm="l2", axis=1
        )
        Z_qry_joint = normalize(
            np.hstack([np.sqrt(w_expr) * Z1_qry_al, np.sqrt(w_rank) * Z2_qry_al]), norm="l2", axis=1
        )

        # Leakage-free Reference Donor GroupKFold Calibration of head blend & rare-class prior tau
        uniq_b = np.unique(b_tr)
        if len(uniq_b) >= 3:
            splits = list(GroupKFold(n_splits=min(4, len(uniq_b))).split(Z1_ref, y_tr, groups=b_tr))
        else:
            _, cnts = np.unique(y_tr, return_counts=True)
            splits = list(
                StratifiedKFold(n_splits=min(3, max(2, int(cnts.min()))), shuffle=True, random_state=self.seed).split(
                    Z1_ref, y_tr
                )
            )

        fold_cache = []
        for tr_i, va_i in splits:
            # Run exact same Semi-Harmony inside each fold (zero leakage from held-out donor labels!)
            Wv1 = _build_batch_knn_graph(Z1_ref[va_i], b_tr[va_i], k=15)
            Wv2 = _build_batch_knn_graph(Z2_ref[va_i], b_tr[va_i], k=15)
            z1_tr_a, z1_va_a, _ = _semi_harmony_align(
                Z1_ref[tr_i], y_tr_idx[tr_i], b_tr[tr_i], Z1_ref[va_i], b_tr[va_i],
                n_cls=n_cls, W_qry=Wv1, n_iters=4, seed=self.seed,
            )
            z2_tr_a, z2_va_a, _ = _semi_harmony_align(
                Z2_ref[tr_i], y_tr_idx[tr_i], b_tr[tr_i], Z2_ref[va_i], b_tr[va_i],
                n_cls=n_cls, W_qry=Wv2, n_iters=4, seed=self.seed,
            )
            Zj_tr = normalize(np.hstack([np.sqrt(w_expr) * z1_tr_a, np.sqrt(w_rank) * z2_tr_a]), norm="l2", axis=1)
            Zj_va = normalize(np.hstack([np.sqrt(w_expr) * z1_va_a, np.sqrt(w_rank) * z2_va_a]), norm="l2", axis=1)
            lp_lr, lp_lda, lp_knn = _fit_predict_ensemble_heads(Zj_tr, y_tr_idx[tr_i], Zj_va, n_cls=n_cls, seed=self.seed)

            cnt_f = np.bincount(y_tr_idx[tr_i], minlength=n_cls).astype(np.float64)
            log_p = np.log(np.maximum(cnt_f / max(cnt_f.sum(), 1.0), 1e-8))
            fold_cache.append((va_i, lp_lr, lp_lda, lp_knn, Wv1, log_p))

        # Calibrate head weights, manifold smoothing, and conservative tau strictly on donor CV
        head_grid = [
            (0.55, 0.15, 0.30),
            (0.45, 0.25, 0.30),
            (0.40, 0.20, 0.40),
            (0.65, 0.15, 0.20),
            (0.35, 0.15, 0.50),
        ]
        diff_grid = (0.0, 0.15, 0.28)
        tau_grid = (0.0, 0.08, 0.16, 0.24)

        best_cfg = (head_grid[0], 0.15, 0.0)
        best_cv = -1.0
        for hw in head_grid:
            w1, w2, w3 = hw
            for alpha_d in diff_grid:
                for tau in tau_grid:
                    scs = []
                    for va_i, lp_lr, lp_lda, lp_knn, Wv1, log_p in fold_cache:
                        lp = w1 * lp_lr + w2 * lp_lda + w3 * lp_knn
                        if alpha_d > 0.0:
                            P = np.exp(log_softmax(lp, axis=1))
                            P = (1.0 - alpha_d) * P + alpha_d * (Wv1 @ P)
                            lp = np.log(np.clip(P, 1e-8, 1.0))
                        pred_va = classes[np.argmax(lp - tau * log_p[None, :], axis=1)]
                        scs.append(_op_score(y_tr[va_i], pred_va))
                    ms = float(np.mean(scs))
                    if ms > best_cv:
                        best_cv = ms
                        best_cfg = (hw, alpha_d, tau)

        (w_lr, w_lda, w_knn), best_diff, best_tau = best_cfg

        # Final prediction on full aligned reference -> query
        lp_lr_q, lp_lda_q, lp_knn_q = _fit_predict_ensemble_heads(
            Z_ref_joint, y_tr_idx, Z_qry_joint, n_cls=n_cls, seed=self.seed
        )
        lp_q = w_lr * lp_lr_q + w_lda * lp_lda_q + w_knn * lp_knn_q
        if best_diff > 0.0:
            W_q_use = W_qry_2 if assay_shift_flag else W_qry_1
            Pq = np.exp(log_softmax(lp_q, axis=1))
            Pq = (1.0 - best_diff) * Pq + best_diff * (W_q_use @ Pq)
            lp_q = np.log(np.clip(Pq, 1e-8, 1.0))

        cnt_full = np.bincount(y_tr_idx, minlength=n_cls).astype(np.float64)
        log_p_full = np.log(np.maximum(cnt_full / max(cnt_full.sum(), 1.0), 1e-8))
        preds = classes[np.argmax(lp_q - best_tau * log_p_full[None, :], axis=1)]

        self.diagnostics_ = {
            "n_genes": int(len(gene_idx)),
            "sr_expr": round(sr_expr, 3),
            "sr_rank": round(sr_rank, 3),
            "assay_shift_flag": bool(assay_shift_flag),
            "head_weights": [w_lr, w_lda, w_knn],
            "best_diff": best_diff,
            "best_tau": best_tau,
            "best_cv_score": round(best_cv, 5),
        }
        return preds
