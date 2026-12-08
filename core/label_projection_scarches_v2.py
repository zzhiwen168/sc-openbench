"""Wave 1A SOTA Architecture: ScArchesRankHybrid-v2/v3 (`scarches_rank_hybrid`) for Open Problems
`task_label_projection`.

Directly builds strictly ON TOP of official `#1 scanvi_scarches` (exact-HVG NB generative backbone)
without diluting its scVI/scANVI latent manifold, adding two principled upgrades:
1. **Exact-HVG scANVI+scArches Backbone**: Trains scVI + scANVI + scArches query surgery strictly
   on the dataset's `hvg` gene subset (zero noisy gene dilution!) and preserves scANVI's native
   calibrated posterior `log P_scanvi(y | x)`.
2. **Assay-Invariant Rank-Cosine MNN View**: Extracts cell-wise rank-transformed expression over
   macro-balanced marker + HVG genes, projects via L2-SVD, and aligns query batches onto the
   reference manifold via chunked cosine MNN barycentric transport (`n_jobs=1`, deterministic) —
   providing monotonic cross-assay invariance (e.g. `10x -> Smart-seq2`).
3. **Regime-Aware Leakage-Free Donor GroupKFold Calibration**:
   - Detects cross-assay domain shift strictly unsupervised from the query-to-reference cosine
     distance ratio in scANVI latent space (`shift_ratio`).
   - Calibrates fusion weight `w_rank` and class-prior logit adjustment `tau` (`-tau * log pi_c`)
     strictly via reference-donor GroupKFold using fast GPU `CosineResMLP` heads (zero query label
     leakage!). Under healthy donor shifts, `w_rank` stays conservative (`<= 0.24`) so scANVI leads
     while logit adjustment & rank-MNN boost rare-class `f1_macro`; under cross-assay shift
     (`shift_ratio > 2.2`), `w_rank` unlocks `[0.40..0.85]` to prevent NB-VAE assay collapse.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize


def _op_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return 0.25 * (2.0 * acc + f1w + f1m)


def _cell_rank_csr(X_csr: sp.csr_matrix) -> sp.csr_matrix:
    """Strictly cell-wise monotonic rank transform (100% invariant to gene scaling & power warps)."""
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


def _select_macro_genes(adata_train: ad.AnnData, max_genes: int = 3000) -> np.ndarray:
    """Combine official HVGs with per-class enrichment markers (protects rare cell types!)."""
    n_vars = adata_train.n_vars
    selected = set()
    if "hvg" in adata_train.var.columns:
        hvg_idx = np.where(adata_train.var["hvg"].values.astype(bool))[0]
        selected.update(hvg_idx.tolist())
    if len(selected) >= max_genes:
        return np.array(sorted(selected)[:max_genes], dtype=np.int64)

    X_n = adata_train.layers["normalized"].tocsr() if "normalized" in adata_train.layers else adata_train.X.tocsr()
    y = adata_train.obs["label"].astype(str).values
    uniq_y = np.unique(y)
    g_mean = np.asarray(X_n.mean(axis=0)).ravel().astype(np.float32)
    per_c = max(15, min(60, (max_genes - len(selected)) // max(len(uniq_y), 1) + 10))
    for c in uniq_y:
        m = y == c
        if m.sum() < 5:
            continue
        c_mean = np.asarray(X_n[m].mean(axis=0)).ravel().astype(np.float32)
        diff = c_mean - g_mean
        top_c = np.argsort(-diff)[:per_c]
        selected.update(top_c.tolist())
    if len(selected) < min(max_genes, n_vars):
        X2 = X_n.copy()
        X2.data = X2.data ** 2
        g_var = np.asarray(X2.mean(axis=0)).ravel() - g_mean ** 2
        for g_i in np.argsort(-g_var):
            selected.add(int(g_i))
            if len(selected) >= max_genes:
                break
    return np.array(sorted(selected)[:max_genes], dtype=np.int64)


def _chunked_cosine_mnn_align(Z_ref: np.ndarray, Z_qry: np.ndarray, k: int = 25, damp: float = 0.65) -> np.ndarray:
    """Deterministic, memory-bounded BLAS SGEMM cosine barycentric alignment (zero n_jobs=-1 stalls)."""
    Zr = np.ascontiguousarray(normalize(Z_ref.astype(np.float32), norm="l2", axis=1))
    Zq = np.ascontiguousarray(normalize(Z_qry.astype(np.float32), norm="l2", axis=1))
    n_q, d = Zq.shape
    n_r = Zr.shape[0]
    k_eff = min(k, n_r)
    Z_al = np.empty_like(Zq)
    q_chunk, r_chunk = 2048, 16384

    for qs in range(0, n_q, q_chunk):
        qe = min(n_q, qs + q_chunk)
        qb = Zq[qs:qe]
        best_sim = None
        best_idx = None
        for rs in range(0, n_r, r_chunk):
            re = min(n_r, rs + r_chunk)
            sim = qb @ Zr[rs:re].T
            kb = min(k_eff, re - rs)
            part = np.argpartition(-sim, kb - 1, axis=1)[:, :kb] if kb < re - rs else np.broadcast_to(np.arange(re - rs)[None, :], sim.shape)
            row = np.arange(qe - qs)[:, None]
            s_sub = sim[row, part]
            i_sub = (part + rs).astype(np.int32)
            if best_sim is None:
                best_sim, best_idx = s_sub, i_sub
            else:
                cs = np.hstack([best_sim, s_sub])
                ci = np.hstack([best_idx, i_sub])
                p2 = np.argpartition(-cs, k_eff - 1, axis=1)[:, :k_eff]
                best_sim, best_idx = cs[row, p2], ci[row, p2]
        # Temperature-weighted barycenter of top-k reference neighbors
        w = np.exp(10.0 * (best_sim - best_sim.max(axis=1, keepdims=True)))
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        bary = np.einsum("ij,ijk->ik", w, Zr[best_idx])
        Z_al[qs:qe] = normalize((1.0 - damp) * qb + damp * bary, norm="l2", axis=1)
    return Z_al


def _chunked_median_knn_dist(Z_query: np.ndarray, Z_ref: np.ndarray, k: int = 10, skip_self: bool = False) -> float:
    Zq = np.ascontiguousarray(normalize(Z_query.astype(np.float32), norm="l2", axis=1))
    Zr = np.ascontiguousarray(normalize(Z_ref.astype(np.float32), norm="l2", axis=1))
    n_q = Zq.shape[0]
    k_eff = min(k + (1 if skip_self else 0), Zr.shape[0])
    dists = []
    for qs in range(0, n_q, 1024):
        qe = min(n_q, qs + 1024)
        sim = Zq[qs:qe] @ Zr.T
        d_mat = np.clip(1.0 - sim, 0.0, 2.0)
        part = np.partition(d_mat, k_eff - 1, axis=1)[:, :k_eff]
        part.sort(axis=1)
        dists.append(part[:, 1:] if (skip_self and k_eff > 1) else part)
    return float(np.median(np.vstack(dists)))


class _CosineResMLP(nn.Module):
    def __init__(self, d_in: int, n_cls: int, hidden: int = 192, dropout: float = 0.25):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_cls, bias=False)
        self.scale = nn.Parameter(torch.tensor(12.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = h + self.drop(F.gelu(self.ln2(self.fc2(self.drop(h)))))
        h = F.normalize(h, dim=-1)
        w = F.normalize(self.head.weight, dim=-1)
        return self.scale * (h @ w.T)


def _train_cosine_mlp(
    X_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    n_cls: int,
    X_va: np.ndarray | None = None,
    y_va_idx: np.ndarray | None = None,
    epochs: int = 32,
    batch_size: int = 256,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[_CosineResMLP, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = _CosineResMLP(X_tr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=2e-2)
    X_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y_tr_idx.astype(np.int64)).to(device)
    n = len(X_tr)
    best_ep, best_loss, best_sd = epochs, float("inf"), None

    for ep in range(1, epochs + 1):
        mdl.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(X_t[idx]), y_t[idx], label_smoothing=0.05)
            loss.backward()
            opt.step()
        if X_va is not None and y_va_idx is not None and ep >= 12 and ep % 4 == 0:
            mdl.eval()
            with torch.no_grad():
                logits = mdl(torch.from_numpy(X_va.astype(np.float32)).to(device))
                vl = float(F.cross_entropy(logits, torch.from_numpy(y_va_idx.astype(np.int64)).to(device)).item())
            if vl < best_loss:
                best_loss, best_ep = vl, ep
                best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    if best_sd is not None:
        mdl.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mdl.eval()
    return mdl, best_ep


def _predict_logprobs(mdl: _CosineResMLP, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    mdl.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 4096):
            xb = torch.from_numpy(X[s : s + 4096].astype(np.float32)).to(device)
            out.append(F.log_softmax(mdl(xb), dim=-1).cpu().numpy().astype(np.float64))
    return np.vstack(out)


class ScArchesRankHybridV2:
    """Exact-HVG scANVI+scArches + Regime-Gated Rank-Cosine MNN & Donor-CV Prior Calibration."""

    def __init__(
        self,
        max_genes: int = 3000,
        svd_dim: int = 96,
        n_latent: int = 30,
        scvi_epochs: int = 100,
        scanvi_epochs: int = 50,
        query_epochs: int = 50,
        seed: int = 0,
    ):
        self.max_genes = max_genes
        self.svd_dim = svd_dim
        self.n_latent = n_latent
        self.scvi_epochs = scvi_epochs
        self.scanvi_epochs = scanvi_epochs
        self.query_epochs = query_epochs
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.diagnostics_: dict = {}

    def fit_predict(self, adata_train: ad.AnnData, adata_test: ad.AnnData) -> np.ndarray:
        import scvi

        scvi.settings.seed = self.seed
        y_tr = adata_train.obs["label"].astype(str).values
        b_tr = adata_train.obs["batch"].astype(str).values
        b_te = adata_test.obs["batch"].astype(str).values

        # 1) View A: Assay-Invariant Rank-Cosine SVD + MNN over macro-balanced gene set
        rk_gene_idx = _select_macro_genes(adata_train, max_genes=self.max_genes)
        X_tr_n = adata_train.layers["normalized"][:, rk_gene_idx] if "normalized" in adata_train.layers else adata_train.layers["counts"][:, rk_gene_idx]
        X_te_n = adata_test.layers["normalized"][:, rk_gene_idx] if "normalized" in adata_test.layers else adata_test.layers["counts"][:, rk_gene_idx]
        R_tr = _cell_rank_csr(X_tr_n)
        R_te = _cell_rank_csr(X_te_n)

        k_svd = min(self.svd_dim, R_tr.shape[0] - 2, R_tr.shape[1] - 1)
        svd = TruncatedSVD(n_components=k_svd, random_state=self.seed).fit(R_tr)
        Z_ref_rk = normalize(svd.transform(R_tr).astype(np.float32), norm="l2", axis=1)
        Z_qry_rk = normalize(svd.transform(R_te).astype(np.float32), norm="l2", axis=1)
        Z_qry_rk_al = Z_qry_rk.copy()
        for ub in np.unique(b_te):
            m = b_te == ub
            if m.sum() >= 20:
                Z_qry_rk_al[m] = _chunked_cosine_mnn_align(Z_ref_rk, Z_qry_rk[m], k=25, damp=0.65)

        # 2) View B: EXACT-HVG Count-Space scVI + scANVI + scArches (100% parity with official #1!)
        if "hvg" in adata_train.var.columns and int(adata_train.var["hvg"].sum()) >= 200:
            hvg_mask = adata_train.var["hvg"].values.astype(bool)
            tr_sc = ad.AnnData(X=adata_train.layers["counts"][:, hvg_mask].copy(), obs={"batch": b_tr, "label": y_tr})
            te_sc = ad.AnnData(X=adata_test.layers["counts"][:, hvg_mask].copy(), obs={"batch": b_te})
        else:
            tr_sc = ad.AnnData(X=adata_train.layers["counts"][:, rk_gene_idx].copy(), obs={"batch": b_tr, "label": y_tr})
            te_sc = ad.AnnData(X=adata_test.layers["counts"][:, rk_gene_idx].copy(), obs={"batch": b_te})

        scvi.model.SCVI.setup_anndata(tr_sc, batch_key="batch", labels_key="label")
        scvi_m = scvi.model.SCVI(
            tr_sc,
            use_layer_norm="both",
            use_batch_norm="none",
            encode_covariates=True,
            dropout_rate=0.2,
            n_hidden=128,
            n_layers=2,
            n_latent=self.n_latent,
        )
        scvi_m.train(max_epochs=self.scvi_epochs, early_stopping=True, enable_progress_bar=False)
        Z_ref_scvi_unsup = normalize(scvi_m.get_latent_representation(tr_sc).astype(np.float32), norm="l2", axis=1)

        scanvi_m = scvi.model.SCANVI.from_scvi_model(scvi_m, unlabeled_category="Unknown")
        scanvi_m.train(max_epochs=self.scanvi_epochs, early_stopping=True, enable_progress_bar=False)

        q_m = scvi.model.SCANVI.load_query_data(te_sc, scanvi_m)
        q_m.train(max_epochs=self.query_epochs, plan_kwargs=dict(weight_decay=0.0), early_stopping=True, enable_progress_bar=False)

        # Unsupervised cross-assay shift detector in scANVI latent space (zero extra VAE training!)
        Z_ref_sc = normalize(scanvi_m.get_latent_representation(tr_sc).astype(np.float32), norm="l2", axis=1)
        Z_qry_sc = normalize(q_m.get_latent_representation(te_sc).astype(np.float32), norm="l2", axis=1)
        rng_sub = np.random.RandomState(self.seed)
        r_sub = Z_ref_sc[rng_sub.choice(len(Z_ref_sc), size=min(2000, len(Z_ref_sc)), replace=False)]
        q_sub = Z_qry_sc[rng_sub.choice(len(Z_qry_sc), size=min(2000, len(Z_qry_sc)), replace=False)]
        d_sc_ref = _chunked_median_knn_dist(r_sub, Z_ref_sc, k=10, skip_self=True)
        d_sc_qry = _chunked_median_knn_dist(q_sub, Z_ref_sc, k=10, skip_self=False)
        scvi_shift_ratio = d_sc_qry / max(d_sc_ref, 1e-4)

        # Native end-to-end scANVI-scArches posterior log-probabilities (never diluted!)
        sc_qry_df = q_m.predict(te_sc, soft=True)
        classes = np.asarray(sc_qry_df.columns.astype(str))
        c2i = {c: i for i, c in enumerate(classes)}
        y_tr_idx = np.array([c2i[c] for c in y_tr], dtype=np.int64)
        sc_qry_lp = np.log(np.clip(sc_qry_df.values.astype(np.float64), 1e-7, 1.0))

        # 3) Fast GPU Leakage-Free Donor GroupKFold Calibration for (w_rank, tau)
        uniq_b = np.unique(b_tr)
        if len(uniq_b) >= 3:
            splits = list(GroupKFold(n_splits=min(4, len(uniq_b))).split(Z_ref_scvi_unsup, y_tr, groups=b_tr))
        else:
            _, cnts = np.unique(y_tr, return_counts=True)
            splits = list(StratifiedKFold(n_splits=min(3, max(2, int(cnts.min()))), shuffle=True, random_state=self.seed).split(Z_ref_scvi_unsup, y_tr))

        scvi_cv_s, rank_cv_s, fold_cache, ep_list = [], [], [], []
        for tr_i, va_i in splits:
            m_sc, ep_s = _train_cosine_mlp(
                Z_ref_scvi_unsup[tr_i], y_tr_idx[tr_i], len(classes),
                X_va=Z_ref_scvi_unsup[va_i], y_va_idx=y_tr_idx[va_i],
                epochs=32, seed=self.seed, device=self.device,
            )
            ep_list.append(ep_s)
            lp_sc_va = _predict_logprobs(m_sc, Z_ref_scvi_unsup[va_i], device=self.device)

            Z_va_rk_al = _chunked_cosine_mnn_align(Z_ref_rk[tr_i], Z_ref_rk[va_i], k=25, damp=0.65)
            m_rk, _ = _train_cosine_mlp(
                Z_ref_rk[tr_i], y_tr_idx[tr_i], len(classes),
                X_va=Z_va_rk_al, y_va_idx=y_tr_idx[va_i],
                epochs=32, seed=self.seed, device=self.device,
            )
            lp_rk_va = _predict_logprobs(m_rk, Z_va_rk_al, device=self.device)

            scvi_cv_s.append(_op_score(y_tr[va_i], classes[np.argmax(lp_sc_va, axis=1)]))
            rank_cv_s.append(_op_score(y_tr[va_i], classes[np.argmax(lp_rk_va, axis=1)]))
            cls_n, cls_c = np.unique(y_tr[tr_i], return_counts=True)
            pmap = dict(zip(cls_n, cls_c / cls_c.sum()))
            log_p = np.array([np.log(max(pmap.get(c, 1e-8), 1e-8)) for c in classes])
            fold_cache.append((va_i, lp_sc_va, lp_rk_va, log_p))

        mean_cv_scvi = float(np.mean(scvi_cv_s))
        mean_cv_rank = float(np.mean(rank_cv_s))

        # Regime-aware fusion gate:
        # - Standard donor shift: keep native exact-HVG scANVI dominant (`w_rank <= 0.20`),
        #   apply donor-CV calibrated prior logit adjustment `tau` + gentle Rank-MNN regularizer!
        # - Severe cross-assay shift (`shift_ratio > 2.2` or rank CV >> scVI CV): unlock high `w_rank`!
        cross_assay_alert = (scvi_shift_ratio > 2.2) or (mean_cv_rank > mean_cv_scvi + 0.025)
        w_rank_grid = (0.40, 0.55, 0.70, 0.85) if cross_assay_alert else (0.0, 0.08, 0.14, 0.20)
        tau_grid = (0.0, 0.10, 0.20, 0.30)

        best_w_rank, best_tau, best_cv = w_rank_grid[1], 0.10, -1.0
        for w_r in w_rank_grid:
            for tau in tau_grid:
                scs = []
                for va_i, lp_sc_va, lp_rk_va, log_p in fold_cache:
                    bl = (1.0 - w_r) * lp_sc_va + w_r * lp_rk_va - tau * log_p[None, :]
                    scs.append(_op_score(y_tr[va_i], classes[np.argmax(bl, axis=1)]))
                ms = float(np.mean(scs))
                if ms > best_cv:
                    best_cv, best_w_rank, best_tau = ms, w_r, tau

        best_ep = max(20, int(round(float(np.median(ep_list))))) if ep_list else 28
        mlp_rk_full, _ = _train_cosine_mlp(Z_ref_rk, y_tr_idx, len(classes), epochs=best_ep, seed=self.seed, device=self.device)
        lp_rk_q = _predict_logprobs(mlp_rk_full, Z_qry_rk_al, device=self.device)

        cls_n, cls_c = np.unique(y_tr, return_counts=True)
        pmap = dict(zip(cls_n, cls_c / cls_c.sum()))
        log_p_full = np.array([np.log(max(pmap.get(c, 1e-8), 1e-8)) for c in classes])

        final_scores = (1.0 - best_w_rank) * sc_qry_lp + best_w_rank * lp_rk_q - best_tau * log_p_full[None, :]
        preds = classes[np.argmax(final_scores, axis=1)]

        self.diagnostics_ = {
            "n_hvg_scvi": int(tr_sc.n_vars),
            "n_rk_genes": int(len(rk_gene_idx)),
            "scvi_shift_ratio": round(scvi_shift_ratio, 3),
            "cross_assay_alert": bool(cross_assay_alert),
            "mean_cv_scvi": round(mean_cv_scvi, 4),
            "mean_cv_rank": round(mean_cv_rank, 4),
            "best_w_rank_mnn": best_w_rank,
            "best_tau_logit_adj": best_tau,
            "best_cv_score": round(best_cv, 5),
        }
        return preds
