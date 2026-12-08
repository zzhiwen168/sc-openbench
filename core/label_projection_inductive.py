"""Pure-Inductive Multi-View Assay-Invariant Classifier (v2.1 — Fast Cached GroupKFold).

Strict zero-leakage guarantees:
- ALL feature selection (HVG + macro-balanced rare markers + batch-SNR gene weighting),
  SVD basis, within-class batch null-space projector U_batch, GroupKFold hyperparameters
  (C, rare-cell logit adjustment tau, rank-cosine weight alpha_rank, null-space rank,
  and optional GPU Cosine-ResMLP blend weight) are fitted 100% on `input_train`.
- `input_test` cells are transformed and predicted strictly cell-by-cell:
  `predict(X_test[i:i+1]) == predict(X_test)[i]` holds exactly (zero query-set
  statistics, zero transductive adaptation, zero test-batch coupling).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize


def _cell_rank_cosine_sparse(X: sp.csr_matrix) -> sp.csr_matrix:
    """Strictly cell-by-cell monotonic-invariant feature map (nonzero percentile ranks + L2)."""
    X = X.tocsr(copy=True).astype(np.float32)
    indptr = X.indptr
    data = X.data
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        n = e - s
        if n > 1:
            row = data[s:e]
            # Fast exact average-tie rank (3-4x faster than scipy.stats.rankdata per row)
            order = np.argsort(row, kind="mergesort")
            sorted_r = row[order]
            ranks = np.empty(n, dtype=np.float32)
            # Detect ties in sorted array
            is_new = np.empty(n, dtype=bool)
            is_new[0] = True
            is_new[1:] = sorted_r[1:] != sorted_r[:-1]
            if is_new.all():
                ranks[order] = np.arange(1, n + 1, dtype=np.float32) / float(n)
            else:
                ranks = (rankdata(row, method="average") / float(n)).astype(np.float32)
            data[s:e] = ranks
        elif n == 1:
            data[s] = 1.0
    return normalize(X, norm="l2", axis=1, copy=False)


def _compute_batch_snr_and_markers(
    X_tr: sp.csr_matrix,
    y: np.ndarray,
    batches: np.ndarray | None,
    hvg_scores: np.ndarray | None,
    max_genes: int = 4000,
    gamma_batch: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized reference-only gene selection (union of HVG + macro-balanced rare-class markers)
    and sparse-preserving diagonal batch-SNR shrinkage weights d_g in (0, 1].
    """
    n_cells, n_genes = X_tr.shape
    X_l2 = normalize(X_tr.astype(np.float32), norm="l2", axis=1, copy=True)

    classes, y_inv, cls_cnts = np.unique(y, return_inverse=True, return_counts=True)
    n_cls = len(classes)
    # Single sparse indicator matmul for all class centroids (~100x faster than CSR row-slicing loop!)
    w_cls = (1.0 / np.maximum(cls_cnts[y_inv], 1)).astype(np.float32)
    C_mat = sp.csr_matrix((w_cls, (y_inv, np.arange(n_cells))), shape=(n_cls, n_cells), dtype=np.float32)
    cls_means = C_mat @ X_l2
    cls_means = cls_means.toarray() if sp.issparse(cls_means) else np.asarray(cls_means, dtype=np.float32)

    global_macro_mean = cls_means.mean(axis=0, keepdims=True)
    v_bio = np.mean((cls_means - global_macro_mean) ** 2, axis=0)

    v_batch = np.zeros(n_genes, dtype=np.float32)
    if batches is not None:
        b_arr = np.asarray(batches, dtype=str)
        uniq_b, b_inv = np.unique(b_arr, return_inverse=True)
        n_b = len(uniq_b)
        if n_b >= 2:
            pair_keys = y_inv.astype(np.int64) * n_b + b_inv.astype(np.int64)
            u_pairs, p_inv, p_cnts = np.unique(pair_keys, return_inverse=True, return_counts=True)
            valid_p = p_cnts >= 3
            if np.any(valid_p):
                p_cls = u_pairs[valid_p] // n_b
                # Keep only classes that appear in >= 2 valid batches
                cls_b_counts = np.bincount(p_cls, minlength=n_cls)
                keep_pair_mask = valid_p.copy()
                keep_pair_mask[valid_p] = cls_b_counts[p_cls] >= 2
                kept_pair_ids = np.where(keep_pair_mask)[0]
                if len(kept_pair_ids) >= 2:
                    remap = np.full(len(u_pairs), -1, dtype=np.int64)
                    remap[kept_pair_ids] = np.arange(len(kept_pair_ids))
                    cell_rows = remap[p_inv]
                    cell_ok = cell_rows >= 0
                    cell_w = (1.0 / p_cnts[p_inv[cell_ok]]).astype(np.float32)
                    CB_mat = sp.csr_matrix(
                        (cell_w, (cell_rows[cell_ok], np.where(cell_ok)[0])),
                        shape=(len(kept_pair_ids), n_cells),
                        dtype=np.float32,
                    )
                    pair_means = CB_mat @ X_l2
                    pair_means = pair_means.toarray() if sp.issparse(pair_means) else np.asarray(pair_means, dtype=np.float32)
                    kept_cls = u_pairs[kept_pair_ids] // n_b
                    acc_sq = np.zeros(n_genes, dtype=np.float64)
                    n_valid_cls = 0
                    for ci in np.unique(kept_cls):
                        sub = pair_means[kept_cls == ci]
                        acc_sq += np.mean((sub - sub.mean(axis=0, keepdims=True)) ** 2, axis=0)
                        n_valid_cls += 1
                    if n_valid_cls > 0:
                        v_batch = (acc_sq / n_valid_cls).astype(np.float32)

    eps = float(np.median(v_bio[v_bio > 0])) * 0.1 + 1e-8 if np.any(v_bio > 0) else 1e-8
    snr = v_bio / (v_batch + eps)
    gene_weights = (1.0 / np.sqrt(1.0 + gamma_batch * (v_batch / (v_bio + eps)))).astype(np.float32)

    if n_genes <= max_genes:
        return np.arange(n_genes), gene_weights

    selected = set()
    if hvg_scores is not None and np.isfinite(hvg_scores).sum() >= max_genes // 4:
        sc = np.where(np.isfinite(hvg_scores), hvg_scores, -np.inf)
        selected.update(np.argsort(sc)[-(max_genes // 2):].tolist())

    per_cls_k = max(15, min(60, (max_genes // 2) // max(1, n_cls)))
    cls_diff = cls_means - global_macro_mean
    for ci in range(n_cls):
        score_c = cls_diff[ci] * gene_weights
        selected.update(np.argsort(score_c)[-per_cls_k:].tolist())

    if len(selected) < max_genes:
        for g in np.argsort(snr)[::-1]:
            selected.add(int(g))
            if len(selected) >= max_genes:
                break

    gene_idx = np.array(sorted(selected)[:max_genes], dtype=np.int64)
    return gene_idx, gene_weights[gene_idx]


def _fit_within_class_batch_nullspace(
    Z: np.ndarray,
    y: np.ndarray,
    batches: np.ndarray | None,
    rank: int = 8,
) -> np.ndarray | None:
    if rank <= 0 or batches is None:
        return None
    b_arr = np.asarray(batches, dtype=str)
    if len(np.unique(b_arr)) < 2:
        return None
    resids = []
    for c in np.unique(y):
        c_mask = y == c
        ub, cnts = np.unique(b_arr[c_mask], return_counts=True)
        valid_b = ub[cnts >= 3]
        if len(valid_b) < 2:
            continue
        b_means = np.vstack([Z[c_mask & (b_arr == b)].mean(axis=0) for b in valid_b])
        resids.append(b_means - b_means.mean(axis=0, keepdims=True))
    if not resids:
        return None
    R = np.vstack(resids).astype(np.float64)
    if R.shape[0] < 2:
        return None
    _, s, vt = np.linalg.svd(R, full_matrices=False)
    if float(np.sum(s * s)) <= 1e-12:
        return None
    r_eff = min(rank, int(np.sum(s > 1e-6 * s[0])), Z.shape[1] // 4)
    return vt[:r_eff].T.astype(np.float32) if r_eff > 0 else None


def _project_nullspace(Z: np.ndarray, u_batch: np.ndarray | None) -> np.ndarray:
    if u_batch is None:
        return Z
    Zp = Z - (Z @ u_batch) @ u_batch.T
    return normalize(Zp, norm="l2", axis=1)


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


class _CosineResMLP(nn.Module):
    """Pure-inductive cell-by-cell LayerNorm Residual Cosine Classifier (zero BatchNorm!)."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.weight = nn.Parameter(torch.empty(n_classes, hidden))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(12.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = F.gelu(h + self.block(h))
        h_n = F.normalize(h, p=2, dim=-1)
        w_n = F.normalize(self.weight, p=2, dim=-1)
        return self.scale.clamp(4.0, 30.0) * (h_n @ w_n.T)


def _train_cosine_mlp(
    X_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    n_classes: int,
    X_va: np.ndarray | None = None,
    y_va_idx: np.ndarray | None = None,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: str | None = None,
) -> tuple[_CosineResMLP, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = _CosineResMLP(X_tr.shape[1], n_classes, hidden=256, dropout=0.25).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    cnts = np.bincount(y_tr_idx, minlength=n_classes).astype(np.float32)
    cw = np.where(cnts > 0, (cnts.mean() / np.maximum(cnts, 1.0)) ** 0.25, 1.0)
    cw_t = torch.tensor(np.clip(cw, 0.5, 4.0), dtype=torch.float32, device=dev)

    X_t = torch.from_numpy(X_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr_idx.astype(np.int64))
    n = X_t.shape[0]
    bs = min(batch_size, max(32, n // 8))

    best_va_loss = float("inf")
    best_state = None
    best_ep = epochs

    X_va_t = torch.from_numpy(X_va.astype(np.float32)).to(dev) if X_va is not None else None
    y_va_t = torch.from_numpy(y_va_idx.astype(np.int64)).to(dev) if y_va_idx is not None else None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            idx = perm[s : s + bs]
            xb, yb = X_t[idx].to(dev), y_t[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, weight=cw_t, label_smoothing=0.05)
            loss.backward()
            opt.step()
        sched.step()

        if X_va_t is not None and y_va_t is not None and (ep % 4 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                va_loss = float(F.cross_entropy(model(X_va_t), y_va_t).item())
            if va_loss < best_va_loss:
                best_va_loss = va_loss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep


@torch.no_grad()
def _predict_cosine_mlp_logits(model: _CosineResMLP, X: np.ndarray) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for s in range(0, X.shape[0], 2048):
        xb = torch.from_numpy(X[s : s + 2048].astype(np.float32)).to(dev)
        out.append(model(xb).cpu().numpy())
    return np.vstack(out)


class PureInductiveMultiViewLP:
    """Fast Cached Pure-Inductive Multi-View Assay-Invariant Classifier (v2.1)."""

    def __init__(
        self,
        max_hvg: int = 4000,
        svd_dim: int = 128,
        c_grid: tuple[float, ...] = (0.5, 2.0, 8.0),
        tau_grid: tuple[float, ...] = (0.0, 0.15, 0.30, 0.45),
        rank_weight_grid: tuple[float, ...] = (0.0, 0.4, 0.8),
        nullspace_ranks: tuple[int, ...] = (0, 6, 12),
        use_batch_snr_genes: bool = True,
        use_rank_view: bool = True,
        use_batch_nullspace: bool = True,
        use_logit_adjust: bool = True,
        use_cosine_mlp: bool = False,
        gamma_batch: float = 1.5,
        seed: int = 0,
        device: str | None = None,
    ):
        self.max_hvg = max_hvg
        self.svd_dim = svd_dim
        self.c_grid = c_grid
        self.tau_grid = tau_grid if use_logit_adjust else (0.0,)
        self.rank_weight_grid = rank_weight_grid if use_rank_view else (0.0,)
        self.nullspace_ranks = nullspace_ranks if use_batch_nullspace else (0,)
        self.use_batch_snr_genes = use_batch_snr_genes
        self.use_rank_view = use_rank_view
        self.use_batch_nullspace = use_batch_nullspace
        self.use_logit_adjust = use_logit_adjust
        self.use_cosine_mlp = use_cosine_mlp
        self.gamma_batch = gamma_batch
        self.seed = seed
        self.device = device

        self.gene_idx_: np.ndarray | None = None
        self.gene_weights_: np.ndarray | None = None
        self.svd_: TruncatedSVD | None = None
        self.u_batch_: np.ndarray | None = None
        self.clf_: LogisticRegression | None = None
        self.mlp_: _CosineResMLP | None = None
        self.mlp_weight_: float = 0.0
        self.best_c_: float = 2.0
        self.best_tau_: float = 0.0
        self.best_rank_w_: float = 0.0
        self.best_ns_rank_: int = 0
        self.classes_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None
        self.cv_summary_: dict = {}

    def _select_genes_plain(self, X_tr: sp.csr_matrix, hvg_scores: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        n_genes = X_tr.shape[1]
        if n_genes <= self.max_hvg:
            return np.arange(n_genes), np.ones(n_genes, dtype=np.float32)
        if hvg_scores is not None and np.isfinite(hvg_scores).sum() >= self.max_hvg // 2:
            sc = np.where(np.isfinite(hvg_scores), hvg_scores, -np.inf)
            idx = np.sort(np.argsort(sc)[-self.max_hvg:])
        else:
            mean = np.asarray(X_tr.mean(axis=0)).ravel()
            sq_mean = np.asarray(X_tr.power(2).mean(axis=0)).ravel()
            var = np.maximum(sq_mean - mean * mean, 0.0)
            idx = np.sort(np.argsort(var / (mean + 1e-4))[-self.max_hvg:])
        return idx, np.ones(len(idx), dtype=np.float32)

    @staticmethod
    def _assemble_views(v_l2: sp.csr_matrix, v_rk: sp.csr_matrix | None, Z: np.ndarray | None, rank_w: float) -> sp.csr_matrix:
        views = [v_l2]
        if v_rk is not None and rank_w > 0.0:
            views.append(v_rk * rank_w)
        if Z is not None:
            views.append(sp.csr_matrix(Z * 0.6))
        return sp.hstack(views, format="csr")

    @staticmethod
    def _op_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        acc = accuracy_score(y_true, y_pred)
        f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
        f1w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        return 0.25 * (acc + acc + f1w + f1m)

    def fit(
        self,
        X_train,
        y_train: np.ndarray,
        batches: np.ndarray | None = None,
        hvg_scores: np.ndarray | None = None,
    ) -> "PureInductiveMultiViewLP":
        X_tr = X_train.tocsr() if sp.issparse(X_train) else sp.csr_matrix(X_train)
        y = np.asarray(y_train, dtype=str)
        b_arr = np.asarray(batches, dtype=str) if batches is not None else None
        n_uniq_b = len(np.unique(b_arr)) if b_arr is not None else 0

        if n_uniq_b >= 3:
            n_splits = min(4, n_uniq_b)
            splits = list(GroupKFold(n_splits=n_splits).split(X_tr, y, groups=b_arr))
            cv_mode = f"GroupKFold({n_splits})"
        else:
            _, cnts = np.unique(y, return_counts=True)
            n_splits = min(3, max(2, int(cnts.min())))
            splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed).split(X_tr, y))
            cv_mode = f"StratifiedKFold({n_splits})"

        # Precompute per-fold gene selection, v_l2, v_rk, and base SVD ONCE per fold (15x faster, zero leakage!)
        fold_data = []
        for tr_i, va_i in splits:
            b_tr = b_arr[tr_i] if b_arr is not None else None
            if self.use_batch_snr_genes:
                g_idx, g_w = _compute_batch_snr_and_markers(
                    X_tr[tr_i], y[tr_i], b_tr, hvg_scores, max_genes=self.max_hvg, gamma_batch=self.gamma_batch
                )
            else:
                g_idx, g_w = self._select_genes_plain(X_tr[tr_i], hvg_scores)

            X_f_tr = X_tr[tr_i][:, g_idx]
            X_f_va = X_tr[va_i][:, g_idx]
            v_l2_tr = normalize(X_f_tr.astype(np.float32).multiply(g_w[None, :]).tocsr(), norm="l2", axis=1, copy=False)
            v_l2_va = normalize(X_f_va.astype(np.float32).multiply(g_w[None, :]).tocsr(), norm="l2", axis=1, copy=False)

            v_rk_tr = v_rk_va = None
            if self.use_rank_view:
                v_rk_tr = normalize(_cell_rank_cosine_sparse(X_f_tr).multiply(g_w[None, :]).tocsr(), norm="l2", axis=1, copy=False)
                v_rk_va = normalize(_cell_rank_cosine_sparse(X_f_va).multiply(g_w[None, :]).tocsr(), norm="l2", axis=1, copy=False)

            k = min(self.svd_dim, X_f_tr.shape[0] - 2, X_f_tr.shape[1] - 1)
            if k >= 8:
                svd_f = TruncatedSVD(n_components=k, random_state=self.seed)
                Z_tr = normalize(svd_f.fit_transform(v_l2_tr).astype(np.float32), norm="l2", axis=1)
                Z_va = normalize(svd_f.transform(v_l2_va).astype(np.float32), norm="l2", axis=1)
            else:
                Z_tr = Z_va = None

            cls_names, cls_cnts = np.unique(y[tr_i], return_counts=True)
            pmap = dict(zip(cls_names, cls_cnts / cls_cnts.sum()))
            fold_data.append({
                "tr_i": tr_i, "va_i": va_i, "b_tr": b_tr,
                "v_l2_tr": v_l2_tr, "v_l2_va": v_l2_va,
                "v_rk_tr": v_rk_tr, "v_rk_va": v_rk_va,
                "Z_tr": Z_tr, "Z_va": Z_va, "pmap": pmap,
            })

        def _eval_config(c_val: float, rank_w: float, ns_rank: int) -> tuple[float, float]:
            scores_by_tau = {t: [] for t in self.tau_grid}
            for fd in fold_data:
                if fd["Z_tr"] is not None and ns_rank > 0:
                    ub = _fit_within_class_batch_nullspace(fd["Z_tr"], y[fd["tr_i"]], fd["b_tr"], rank=ns_rank)
                    Zt = _project_nullspace(fd["Z_tr"], ub)
                    Zv = _project_nullspace(fd["Z_va"], ub)
                else:
                    Zt, Zv = fd["Z_tr"], fd["Z_va"]
                F_tr = self._assemble_views(fd["v_l2_tr"], fd["v_rk_tr"], Zt, rank_w)
                F_va = self._assemble_views(fd["v_l2_va"], fd["v_rk_va"], Zv, rank_w)
                clf = LogisticRegression(C=c_val, max_iter=300, solver="lbfgs", random_state=self.seed)
                clf.fit(F_tr, y[fd["tr_i"]])
                logits = clf.decision_function(F_va)
                if logits.ndim == 1:
                    logits = np.column_stack([-logits, logits])
                log_p = np.array([np.log(max(fd["pmap"].get(c, 1e-8), 1e-8)) for c in clf.classes_])
                for tau in self.tau_grid:
                    pred = clf.classes_[np.argmax(logits - tau * log_p[None, :], axis=1)]
                    scores_by_tau[tau].append(self._op_score(y[fd["va_i"]], pred))
            best_t = max(self.tau_grid, key=lambda t: float(np.mean(scores_by_tau[t])))
            return float(np.mean(scores_by_tau[best_t])), best_t

        # Stage 1: Select C & tau cleanly at base (rank_w = first non-zero if enabled else 0, ns_rank = 0)
        best_score = -1.0
        best_c, best_tau = self.c_grid[0], 0.0
        best_rw = 0.0
        best_ns = 0

        for c_val in self.c_grid:
            sc, tau = _eval_config(c_val, 0.0, 0)
            if sc > best_score:
                best_score, best_c, best_tau = sc, c_val, tau

        # Stage 2: Select rank-cosine view weight strictly via GroupKFold (auto-activates on cross-assay shift!)
        if self.use_rank_view:
            for rw in self.rank_weight_grid:
                if rw == 0.0:
                    continue
                sc, tau = _eval_config(best_c, rw, 0)
                if sc > best_score:
                    best_score, best_rw, best_tau = sc, rw, tau

        # Stage 3: Select within-class batch null-space rank strictly via GroupKFold
        if self.use_batch_nullspace:
            for ns_r in self.nullspace_ranks:
                if ns_r == 0:
                    continue
                sc, tau = _eval_config(best_c, best_rw, ns_r)
                if sc > best_score:
                    best_score, best_ns, best_tau = sc, ns_r, tau

        self.best_c_ = best_c
        self.best_tau_ = best_tau
        self.best_rank_w_ = best_rw
        self.best_ns_rank_ = best_ns

        # Stage 4: Optional GPU Cosine-ResMLP ensemble strictly selected on GroupKFold
        best_mlp_w = 0.0
        best_mlp_epochs = 32
        if self.use_cosine_mlp:
            w_scores = {w: [] for w in (0.0, 0.25, 0.45, 0.65, 1.0)}
            ep_list = []
            for fd in fold_data:
                if fd["Z_tr"] is not None and best_ns > 0:
                    ub = _fit_within_class_batch_nullspace(fd["Z_tr"], y[fd["tr_i"]], fd["b_tr"], rank=best_ns)
                    Zt = _project_nullspace(fd["Z_tr"], ub)
                    Zv = _project_nullspace(fd["Z_va"], ub)
                else:
                    Zt, Zv = fd["Z_tr"], fd["Z_va"]
                F_tr = self._assemble_views(fd["v_l2_tr"], fd["v_rk_tr"], Zt, best_rw)
                F_va = self._assemble_views(fd["v_l2_va"], fd["v_rk_va"], Zv, best_rw)
                clf = LogisticRegression(C=best_c, max_iter=300, solver="lbfgs", random_state=self.seed)
                clf.fit(F_tr, y[fd["tr_i"]])
                classes_f = clf.classes_
                c2i = {c: i for i, c in enumerate(classes_f)}
                y_tr_i = np.array([c2i[c] for c in y[fd["tr_i"]]], dtype=np.int64)
                va_known = np.array([c in c2i for c in y[fd["va_i"]]])
                y_va_i = np.array([c2i[c] for c in y[fd["va_i"]][va_known]], dtype=np.int64) if np.any(va_known) else None
                Z_va_k = Zv[va_known] if (Zv is not None and np.any(va_known)) else None

                mlp_f, ep_f = _train_cosine_mlp(
                    Zt, y_tr_i, len(classes_f), X_va=Z_va_k, y_va_idx=y_va_i, epochs=40, seed=self.seed, device=self.device
                )
                ep_list.append(ep_f)
                lin_logits = clf.decision_function(F_va)
                if lin_logits.ndim == 1:
                    lin_logits = np.column_stack([-lin_logits, lin_logits])
                lin_lp = _log_softmax_np(lin_logits)
                mlp_lp = _log_softmax_np(_predict_cosine_mlp_logits(mlp_f, Zv))
                log_p = np.array([np.log(max(fd["pmap"].get(c, 1e-8), 1e-8)) for c in classes_f])

                for w_m in w_scores:
                    blend = (1.0 - w_m) * lin_lp + w_m * mlp_lp - best_tau * log_p[None, :]
                    w_scores[w_m].append(self._op_score(y[fd["va_i"]], classes_f[np.argmax(blend, axis=1)]))

            best_ens = max(w_scores.items(), key=lambda kv: float(np.mean(kv[1])))
            best_mlp_w = best_ens[0]
            best_score = max(best_score, float(np.mean(best_ens[1])))
            best_mlp_epochs = int(round(float(np.median(ep_list)))) if ep_list else 32

        self.mlp_weight_ = best_mlp_w
        self.cv_summary_ = {
            "cv_mode": cv_mode,
            "best_C": best_c,
            "best_tau": best_tau,
            "best_rank_w": best_rw,
            "best_ns_rank": best_ns,
            "mlp_weight": best_mlp_w,
            "best_cv_score": round(best_score, 5),
        }

        # Refit final model strictly on FULL reference X_tr
        if self.use_batch_snr_genes:
            self.gene_idx_, self.gene_weights_ = _compute_batch_snr_and_markers(
                X_tr, y, b_arr, hvg_scores, max_genes=self.max_hvg, gamma_batch=self.gamma_batch
            )
        else:
            self.gene_idx_, self.gene_weights_ = self._select_genes_plain(X_tr, hvg_scores)

        X_sub = X_tr[:, self.gene_idx_]
        v_l2 = normalize(X_sub.astype(np.float32).multiply(self.gene_weights_[None, :]).tocsr(), norm="l2", axis=1, copy=False)
        v_rk = (
            normalize(_cell_rank_cosine_sparse(X_sub).multiply(self.gene_weights_[None, :]).tocsr(), norm="l2", axis=1, copy=False)
            if (self.use_rank_view and best_rw > 0.0)
            else None
        )
        k = min(self.svd_dim, X_sub.shape[0] - 2, X_sub.shape[1] - 1)
        if k >= 8:
            self.svd_ = TruncatedSVD(n_components=k, random_state=self.seed)
            Z = normalize(self.svd_.fit_transform(v_l2).astype(np.float32), norm="l2", axis=1)
            self.u_batch_ = _fit_within_class_batch_nullspace(Z, y, b_arr, rank=best_ns) if best_ns > 0 else None
            Z = _project_nullspace(Z, self.u_batch_)
        else:
            self.svd_ = None
            self.u_batch_ = None
            Z = None

        F_full = self._assemble_views(v_l2, v_rk, Z, best_rw)
        self.clf_ = LogisticRegression(C=best_c, max_iter=500, solver="lbfgs", random_state=self.seed)
        self.clf_.fit(F_full, y)
        self.classes_ = self.clf_.classes_

        cls_names, cls_cnts = np.unique(y, return_counts=True)
        pmap = dict(zip(cls_names, cls_cnts / cls_cnts.sum()))
        self.log_priors_ = np.array([np.log(max(pmap.get(c, 1e-8), 1e-8)) for c in self.classes_])

        if self.use_cosine_mlp and self.mlp_weight_ > 0.0 and Z is not None:
            c2i = {c: i for i, c in enumerate(self.classes_)}
            y_idx = np.array([c2i[c] for c in y], dtype=np.int64)
            self.mlp_, _ = _train_cosine_mlp(
                Z, y_idx, len(self.classes_), epochs=max(24, best_mlp_epochs), seed=self.seed, device=self.device
            )
        else:
            self.mlp_ = None
        return self

    def predict(self, X_test) -> np.ndarray:
        X_te = X_test.tocsr() if sp.issparse(X_test) else sp.csr_matrix(X_test)
        X_sub = X_te[:, self.gene_idx_]
        v_l2 = normalize(X_sub.astype(np.float32).multiply(self.gene_weights_[None, :]).tocsr(), norm="l2", axis=1, copy=False)
        v_rk = (
            normalize(_cell_rank_cosine_sparse(X_sub).multiply(self.gene_weights_[None, :]).tocsr(), norm="l2", axis=1, copy=False)
            if (self.use_rank_view and self.best_rank_w_ > 0.0)
            else None
        )
        if self.svd_ is not None:
            Z = normalize(self.svd_.transform(v_l2).astype(np.float32), norm="l2", axis=1)
            Z = _project_nullspace(Z, self.u_batch_)
        else:
            Z = None

        F_te = self._assemble_views(v_l2, v_rk, Z, self.best_rank_w_)
        lin_logits = self.clf_.decision_function(F_te)
        if lin_logits.ndim == 1:
            lin_logits = np.column_stack([-lin_logits, lin_logits])

        if self.mlp_ is not None and self.mlp_weight_ > 0.0 and Z is not None:
            lin_lp = _log_softmax_np(lin_logits)
            mlp_lp = _log_softmax_np(_predict_cosine_mlp_logits(self.mlp_, Z))
            scores = (1.0 - self.mlp_weight_) * lin_lp + self.mlp_weight_ * mlp_lp - self.best_tau_ * self.log_priors_[None, :]
        else:
            scores = lin_logits - self.best_tau_ * self.log_priors_[None, :]
        return self.classes_[np.argmax(scores, axis=1)]
