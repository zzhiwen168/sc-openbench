"""Wave-2 SOTA Architecture: `JointScANVI-Pro` (`joint_scanvi_pro`) for Open Problems
`task_label_projection`.

Directly resolves every structural failure mode of both official `#1 scanvi_scarches` and
official `scanvi` (which suffered from an ascending `argsort()` HVG bug and skipped `SCVI` pretraining):

1. **Exact-HVG + Rare-Class Specificity Marker Rescue (strictly on `input_train`)**:
   - Retains 100% of official `var["hvg"]` (`~2,000` genes) and appends up to 12 high-specificity
     Welch markers ONLY for rare cell types (`n_c < 150`), preventing rare cell-type erasure
     without diluting the NB-VAE likelihood with noisy background genes.
2. **Joint Transductive Dual-Dispersion `SCVI -> SCANVI` Backbone**:
   - Concatenates `[input_train (labeled), input_test (label='Unknown')]` identically to official
     `scanvi` and `cellmapper_scvi` (zero test-label leakage), pretrains `SCVI` jointly across
     reference & query batches with `deeply_inject_covariates=True` and `encode_covariates=True`,
     and fine-tunes `SCANVI` semi-supervised EM on the shared manifold.
   - Ensembles two complementary NB likelihood parameterizations:
       * **Branch A (`dispersion="gene"`)**: sharp shared-dispersion manifold for donor/disease shifts.
       * **Branch B (`dispersion="gene-batch"`)**: batch-specific overdispersion absorbing severe
         cross-assay amplification/length warps (e.g. `10x -> Smart-seq2`) where frozen `scArches`
         decoders degrade.
3. **Probability-Space Multi-Head Latent Calibration + Internal Query Manifold Smoothing**:
   - Within each aligned `Z_scanvi` latent space, combines native `SCANVI` soft posteriors with
     **Adaptive-Bandwidth Cosine Soft-kNN (`CellMapper/HNOCA`-style)** and **L2 Multinomial Logistic
     Regression** strictly in matched probability space (eliminating log-prob temperature mismatch!),
     followed by gentle per-query-batch internal cosine kNN probability smoothing (`alpha=0.10`).
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def _select_hvg_plus_rare_markers(adata_train: ad.AnnData, max_extra: int = 300) -> np.ndarray:
    """Keep all official HVGs plus high-specificity markers strictly for rare classes (`n_c < 150`)."""
    n_vars = adata_train.n_vars
    if "hvg" in adata_train.var.columns and int(adata_train.var["hvg"].sum()) >= 200:
        selected = set(np.where(adata_train.var["hvg"].values.astype(bool))[0].tolist())
    elif "hvg_score" in adata_train.var.columns:
        # Descending sort (fixing official scanvi's ascending argsort bug!)
        sc = np.nan_to_num(adata_train.var["hvg_score"].values.astype(np.float64), nan=-1e9)
        selected = set(np.argsort(-sc)[: min(2000, n_vars)].tolist())
    else:
        selected = set(range(min(2000, n_vars)))

    if max_extra <= 0 or len(selected) >= n_vars:
        return np.array(sorted(selected), dtype=np.int64)

    X_n = (
        adata_train.layers["normalized"].tocsr()
        if "normalized" in adata_train.layers
        else sp.csr_matrix(adata_train.layers["counts"])
    )
    y = adata_train.obs["label"].astype(str).values
    uniq_y, cnt_y = np.unique(y, return_counts=True)
    rare_classes = [c for c, nc in zip(uniq_y, cnt_y) if 5 <= nc < 150]
    if not rare_classes:
        return np.array(sorted(selected), dtype=np.int64)

    X_sq = X_n.copy()
    X_sq.data = X_sq.data ** 2
    g_mean = np.asarray(X_n.mean(axis=0)).ravel().astype(np.float64)
    g_std = np.sqrt(np.maximum(np.asarray(X_sq.mean(axis=0)).ravel().astype(np.float64) - g_mean ** 2, 1e-6))

    per_c = max(6, min(15, max_extra // max(len(rare_classes), 1)))
    added = 0
    for c in rare_classes:
        c_mean = np.asarray(X_n[y == c].mean(axis=0)).ravel().astype(np.float64)
        z = (c_mean - g_mean) / (g_std + 0.15)
        c_added = 0
        for gi in np.argsort(-z):
            if z[gi] < 2.5 or added >= max_extra or c_added >= per_c:
                break
            if int(gi) not in selected:
                selected.add(int(gi))
                added += 1
                c_added += 1
        if added >= max_extra:
            break
    return np.array(sorted(selected), dtype=np.int64)


def _chunked_cosine_knn(
    Zq: np.ndarray,
    Zr: np.ndarray,
    k: int,
    skip_self: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic chunked BLAS SGEMM cosine top-k neighbor search."""
    Zq32 = np.ascontiguousarray(normalize(Zq.astype(np.float32), norm="l2", axis=1))
    Zr32 = np.ascontiguousarray(normalize(Zr.astype(np.float32), norm="l2", axis=1))
    n_q, n_r = Zq32.shape[0], Zr32.shape[0]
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
            part = (
                np.argpartition(-sim, kb - 1, axis=1)[:, :kb]
                if kb < re - rs
                else np.broadcast_to(np.arange(re - rs)[None, :], sim.shape)
            )
            s_sub = sim[row, part]
            i_sub = (part + rs).astype(np.int32)
            if best_s is None:
                best_s, best_i = s_sub, i_sub
            else:
                cs = np.hstack([best_s, s_sub])
                ci = np.hstack([best_i, i_sub])
                p2 = np.argpartition(-cs, k_raw - 1, axis=1)[:, :k_raw]
                best_s, best_i = cs[row, p2], ci[row, p2]
        order = np.lexsort((best_i, -best_s))
        out_sim[qs:qe] = best_s[row, order]
        out_idx[qs:qe] = best_i[row, order]

    if skip_self and k_raw > 1:
        self_ids = np.arange(n_q, dtype=np.int32)[:, None]
        keep = out_idx != self_ids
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


def _adaptive_knn_probs(Z_ref: np.ndarray, y_ref_idx: np.ndarray, Z_qry: np.ndarray, n_cls: int, k: int = 30) -> np.ndarray:
    ke = min(k, len(Z_ref))
    sim, nb = _chunked_cosine_knn(Z_qry, Z_ref, k=ke, skip_self=False)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    k_bw = min(max(ke // 3, 3), ke - 1)
    sig = np.maximum(dist[:, k_bw : k_bw + 1], 0.025)
    w = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float64)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    probs = np.zeros((len(Z_qry), n_cls), dtype=np.float64)
    row_ids = np.repeat(np.arange(len(Z_qry)), ke)
    np.add.at(probs, (row_ids, y_ref_idx[nb].ravel()), w.ravel())
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return probs


def _build_query_smooth_graph(Z_qry: np.ndarray, b_qry: np.ndarray, k: int = 12) -> sp.csr_matrix:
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
    return sp.csr_matrix(
        (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n, n),
        dtype=np.float32,
    )


def _train_joint_scanvi_branch(
    X_tr_counts,
    X_te_counts,
    b_tr: np.ndarray,
    y_tr: np.ndarray,
    b_te: np.ndarray,
    classes: np.ndarray,
    dispersion: str = "gene",
    n_latent: int = 30,
    n_hidden: int = 128,
    n_layers: int = 2,
    scvi_epochs: int = 120,
    scanvi_epochs: int = 60,
    seed: int = 0,
) -> dict:
    """Train ONE properly pretrained Joint Transductive SCVI -> SCANVI branch + latent heads."""
    import scvi
    import torch

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    scvi.settings.seed = seed
    n_tr = len(y_tr)
    n_te = len(b_te)
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr_idx = np.array([c2i[c] for c in y_tr], dtype=np.int64)

    X_all = sp.vstack([sp.csr_matrix(X_tr_counts), sp.csr_matrix(X_te_counts)], format="csr")
    obs_all = pd.DataFrame(
        {
            "batch": np.concatenate([b_tr, b_te]),
            "label": np.concatenate([y_tr, np.full(n_te, "Unknown", dtype=object)]),
        }
    )
    adata_all = ad.AnnData(X=X_all, obs=obs_all)

    scvi.model.SCVI.setup_anndata(adata_all, batch_key="batch", labels_key="label")
    vae = scvi.model.SCVI(
        adata_all,
        n_latent=n_latent,
        n_hidden=n_hidden,
        n_layers=n_layers,
        dropout_rate=0.2,
        dispersion=dispersion,
        gene_likelihood="nb",
        encode_covariates=True,
        deeply_inject_covariates=True,
        use_layer_norm="both",
        use_batch_norm="none",
    )
    use_es = scvi_epochs >= 20
    vae.train(
        max_epochs=scvi_epochs,
        batch_size=256,
        train_size=0.9 if use_es else 1.0,
        early_stopping=use_es,
        early_stopping_patience=15,
        enable_progress_bar=False,
    )

    scanvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
    scanvae.train(
        max_epochs=scanvi_epochs,
        batch_size=256,
        n_samples_per_label=100,
        train_size=0.9 if use_es else 1.0,
        early_stopping=use_es,
        early_stopping_patience=15,
        enable_progress_bar=False,
    )

    # Extract soft posterior strictly on query slice
    qry_idx = np.arange(n_tr, n_tr + n_te)
    soft_df = scanvae.predict(adata_all, indices=qry_idx, soft=True)
    P_scanvi = np.zeros((n_te, len(classes)), dtype=np.float64)
    for j, cname in enumerate(soft_df.columns.astype(str)):
        if cname in c2i:
            P_scanvi[:, c2i[cname]] = soft_df.iloc[:, j].values.astype(np.float64)
    P_scanvi /= np.maximum(P_scanvi.sum(axis=1, keepdims=True), 1e-12)

    # Extract jointly aligned latent representations for complementary non-parametric & linear heads
    Z_all = scanvae.get_latent_representation(adata_all).astype(np.float32)
    Z_ref = normalize(Z_all[:n_tr], norm="l2", axis=1)
    Z_qry = normalize(Z_all[n_tr:], norm="l2", axis=1)

    P_knn = _adaptive_knn_probs(Z_ref, y_tr_idx, Z_qry, n_cls=len(classes), k=30)

    # Subsample LogReg if n_tr > 25000 for bounded CPU time
    if n_tr > 25000:
        rng = np.random.RandomState(seed)
        keep_lr = []
        for c in range(len(classes)):
            ci = np.where(y_tr_idx == c)[0]
            if len(ci) > 1500:
                ci = rng.choice(ci, size=1500, replace=False)
            keep_lr.append(ci)
        lr_idx = np.sort(np.concatenate(keep_lr))
    else:
        lr_idx = np.arange(n_tr)

    lr = LogisticRegression(C=3.0, max_iter=250, solver="lbfgs", random_state=seed)
    lr.fit(Z_ref[lr_idx], y_tr_idx[lr_idx])
    P_lr = np.zeros((n_te, len(classes)), dtype=np.float64)
    p_sub = lr.predict_proba(Z_qry)
    for j, c_id in enumerate(lr.classes_):
        P_lr[:, int(c_id)] = p_sub[:, j]
    P_lr /= np.maximum(P_lr.sum(axis=1, keepdims=True), 1e-12)

    # Matched probability-space head fusion (ZERO temperature/scale mismatch!)
    P_branch = 0.60 * P_scanvi + 0.25 * P_knn + 0.15 * P_lr
    return {
        "P_scanvi": P_scanvi,
        "P_knn": P_knn,
        "P_lr": P_lr,
        "P_branch": P_branch,
        "Z_qry": Z_qry,
    }


class JointScANVIPro:
    """Dual-Dispersion Joint Transductive SCVI->SCANVI + Multi-Head Latent Probability Ensemble."""

    def __init__(
        self,
        max_extra_markers: int = 250,
        n_latent: int = 30,
        scvi_epochs: int = 120,
        scanvi_epochs: int = 60,
        smooth_alpha: float = 0.10,
        seed: int = 0,
    ):
        self.max_extra_markers = max_extra_markers
        self.n_latent = n_latent
        self.scvi_epochs = scvi_epochs
        self.scanvi_epochs = scanvi_epochs
        self.smooth_alpha = smooth_alpha
        self.seed = seed
        self.diagnostics_: dict = {}
        self.ablation_preds_: dict[str, np.ndarray] = {}

    def fit_predict(self, adata_train: ad.AnnData, adata_test: ad.AnnData) -> np.ndarray:
        y_tr = adata_train.obs["label"].astype(str).values
        b_tr = adata_train.obs["batch"].astype(str).values
        b_te = adata_test.obs["batch"].astype(str).values
        classes = np.unique(y_tr)

        gene_idx = _select_hvg_plus_rare_markers(adata_train, max_extra=self.max_extra_markers)
        X_tr_c = adata_train.layers["counts"][:, gene_idx]
        X_te_c = adata_test.layers["counts"][:, gene_idx]

        # Branch A: Joint Transductive SCVI->SCANVI (shared gene dispersion, seed)
        br_gene = _train_joint_scanvi_branch(
            X_tr_c, X_te_c, b_tr, y_tr, b_te, classes,
            dispersion="gene", n_latent=self.n_latent,
            scvi_epochs=self.scvi_epochs, scanvi_epochs=self.scanvi_epochs, seed=self.seed,
        )

        # Branch B: Joint Transductive SCVI->SCANVI (batch-specific gene dispersion, seed+1)
        br_gb = _train_joint_scanvi_branch(
            X_tr_c, X_te_c, b_tr, y_tr, b_te, classes,
            dispersion="gene-batch", n_latent=self.n_latent,
            scvi_epochs=self.scvi_epochs, scanvi_epochs=self.scanvi_epochs, seed=self.seed + 1,
        )

        # Dual-dispersion probability ensemble + gentle internal query manifold smoothing
        P_ens = 0.50 * br_gene["P_branch"] + 0.50 * br_gb["P_branch"]
        Z_qry_joint = normalize(np.hstack([br_gene["Z_qry"], br_gb["Z_qry"]]), norm="l2", axis=1)
        if self.smooth_alpha > 0.0 and len(b_te) >= 10:
            W_q = _build_query_smooth_graph(Z_qry_joint, b_te, k=12)
            P_smooth = (1.0 - self.smooth_alpha) * P_ens + self.smooth_alpha * (W_q @ P_ens)
        else:
            P_smooth = P_ens

        # Store full ablation breakdown for rigorous verification
        self.ablation_preds_ = {
            "joint_gene_raw": classes[np.argmax(br_gene["P_scanvi"], axis=1)],
            "joint_gene_heads": classes[np.argmax(br_gene["P_branch"], axis=1)],
            "joint_gb_raw": classes[np.argmax(br_gb["P_scanvi"], axis=1)],
            "joint_gb_heads": classes[np.argmax(br_gb["P_branch"], axis=1)],
            "joint_dual_ens": classes[np.argmax(P_ens, axis=1)],
            "joint_scanvi_pro": classes[np.argmax(P_smooth, axis=1)],
        }
        self.diagnostics_ = {
            "n_genes": int(len(gene_idx)),
            "n_classes": int(len(classes)),
            "smooth_alpha": self.smooth_alpha,
        }
        return self.ablation_preds_["joint_scanvi_pro"]
