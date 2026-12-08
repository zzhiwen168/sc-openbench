"""Exact official-parity metric evaluators & numerical audit helpers."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error


def to_dense(x) -> np.ndarray:
    if sp.issparse(x):
        return x.toarray()
    return np.asarray(x)


def log1p_cp10k(counts: np.ndarray) -> np.ndarray:
    """Exact match to scanpy normalize_total(target_sum=10000) + log1p."""
    x = np.asarray(counts, dtype=np.float64)
    row_sums = x.sum(axis=1, keepdims=True)
    scale = np.where(row_sums > 0, 10000.0 / np.where(row_sums > 0, row_sums, 1.0), 0.0)
    return np.log1p(x * scale)


def denoising_mse(test_counts: np.ndarray, denoised: np.ndarray) -> float:
    return float(mean_squared_error(log1p_cp10k(test_counts), log1p_cp10k(denoised)))


def denoising_poisson_dual(
    test_counts: np.ndarray,
    denoised: np.ndarray,
    train_sum: float,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Dual-accounting Poisson metrics:
    - true_poisson_nll: mean(mu - y * log(mu + eps)), minimized at mu == y
    - poisson_deviance: 2 * mean(y * log((y + eps)/(mu + eps)) - (y - mu)) >= 0
    - v2_upstream_buggy_raw: exact line 31 of task_denoising@623322275832 (arg-order reversed)
    """
    y = np.asarray(test_counts, dtype=np.float64)
    target_sum = float(y.sum())
    mu = np.clip(np.asarray(denoised, dtype=np.float64), 0.0, None) * (target_sum / float(train_sum))
    true_nll = float(np.mean(mu - y * np.log(mu + eps)))
    # Positive deviance (0 when mu == y)
    nz = y > 0
    dev_term = np.where(nz, y * np.log((y + eps) / (mu + eps)), 0.0) - (y - mu)
    deviance = float(2.0 * np.mean(dev_term))
    v2_buggy = float(np.mean(y - mu * np.log(y + eps)))
    return {
        "true_poisson_nll": true_nll,
        "poisson_deviance": deviance,
        "v2_upstream_buggy_raw": v2_buggy,
    }


def label_projection_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=str)
    yp = np.asarray(y_pred, dtype=str)
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(yt, yp, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(yt, yp, average="weighted", zero_division=0)),
    }


def chunked_axis_spearman(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    axis: int = 1,
    chunk_size: int = 256,
) -> np.ndarray:
    """Memory-bounded exact Spearman along axis (chunking strictly along non-ranking axis).
    Matches OpenProblems task_predict_modality R semantics:
    - non-finite entries mapped to 0.0
    - average rank for ties
    - constant vectors return 0.0
    """
    yt = np.array(y_true, dtype=np.float64, copy=True)
    yp = np.array(y_pred, dtype=np.float64, copy=True)
    yt[~np.isfinite(yt)] = 0.0
    yp[~np.isfinite(yp)] = 0.0
    if axis == 0:
        yt, yp = yt.T, yp.T
    n = yt.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        for i in range(start, end):
            rt = rankdata(yt[i], method="average")
            rp = rankdata(yp[i], method="average")
            rt -= rt.mean()
            rp -= rp.mean()
            denom = np.linalg.norm(rt) * np.linalg.norm(rp)
            out[i] = float(np.dot(rt, rp) / denom) if denom > 0 else 0.0
    return out
