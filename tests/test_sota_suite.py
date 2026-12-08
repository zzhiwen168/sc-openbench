"""Unit & Determinism Smoke Suite for `sc_openbench` core modules.

Verifies bit-exact determinism (`max_abs_diff == 0.0`), finite outputs, and shape invariants
across pure-Python core implementations:
  - `svg_spectral_gp` (`SpectralGP-SVG`)
  - `predict_modality_sparse_ridge` (`HybridKernel-PM`)
  - `batch_integration_harmony_eb` (`HarmonyEB-Graph`)
  - `cyto_anchor_spline` (`AnchorSpline-EB`)
"""
import numpy as np
import scipy.sparse as sp

from core.batch_integration_harmony_eb import fit_harmony_eb_graph
from core.cyto_anchor_spline import fit_cyto_anchor_spline
from core.grn_spectral_copula import infer_spectral_copula_grn
from core.predict_modality_sparse_ridge import HybridMultiModalKernelPM
from core.spatial_deconv_nb import fit_platform_nb_deconv
from core.svg_spectral_gp import score_spectral_gp_svg


def test_spectral_gp_svg_determinism_and_ranking():
    rng = np.random.RandomState(0)
    n, g = 180, 20
    coords = rng.uniform(0.0, 10.0, size=(n, 2)).astype(np.float32)
    X = rng.poisson(2.0, size=(n, g)).astype(np.float32)
    # Inject strong spatial signal into gene 0
    X[:, 0] = rng.poisson(np.exp(1.5 * np.sin(coords[:, 0] * 0.8))).astype(np.float32)
    X_sp = sp.csr_matrix(X)
    s1 = score_spectral_gp_svg(X_sp, coords, seed=0)
    s2 = score_spectral_gp_svg(X_sp, coords, seed=0)
    assert s1.shape == (g,)
    assert np.isfinite(s1).all()
    assert float(np.abs(s1 - s2).max()) == 0.0
    assert int(np.argmax(s1)) == 0


def test_hybrid_kernel_pm_determinism():
    rng = np.random.RandomState(1)
    n_tr, n_te, p, q = 120, 40, 60, 25
    X_tr = sp.csr_matrix(np.maximum(rng.normal(0.5, 1.0, size=(n_tr, p)), 0.0).astype(np.float32))
    X_te = sp.csr_matrix(np.maximum(rng.normal(0.5, 1.0, size=(n_te, p)), 0.0).astype(np.float32))
    W = rng.normal(0.0, 0.4, size=(p, q)).astype(np.float32)
    Y_tr = sp.csr_matrix(np.maximum(X_tr.toarray() @ W + 0.5, 0.0).astype(np.float32))
    b_tr = np.array([f"b{i % 3}" for i in range(n_tr)])
    b_te = np.array(["b_test"] * n_te)

    p1 = HybridMultiModalKernelPM(seed=0).fit_predict(X_tr, Y_tr, X_te, b_tr, b_te)
    p2 = HybridMultiModalKernelPM(seed=0).fit_predict(X_tr, Y_tr, X_te, b_tr, b_te)
    assert p1.shape == (n_te, q)
    assert np.isfinite(p1.data).all()
    assert float(np.abs((p1 - p2).toarray()).max()) == 0.0


def test_harmony_eb_graph_determinism():
    rng = np.random.RandomState(2)
    n, g = 160, 80
    X = sp.csr_matrix(np.maximum(rng.normal(0.5, 1.0, size=(n, g)), 0.0).astype(np.float32))
    batches = np.array([f"b{i % 3}" for i in range(n)])
    r1 = fit_harmony_eb_graph(X, batches, n_pcs=16, k_neighbors=15, seed=0)
    r2 = fit_harmony_eb_graph(X, batches, n_pcs=16, k_neighbors=15, seed=0)
    assert r1["corrected_counts"].shape == (n, g)
    assert r1["X_emb"].shape == (n, 16)
    assert r1["connectivities"].shape == (n, n)
    assert float(np.abs(r1["X_emb"] - r2["X_emb"]).max()) == 0.0
    assert float(np.abs((r1["corrected_counts"] - r2["corrected_counts"]).toarray()).max()) == 0.0
    assert float(np.abs((r1["connectivities"] - r2["connectivities"]).toarray()).max()) == 0.0


def test_cyto_anchor_spline_determinism():
    rng = np.random.RandomState(3)
    n, m = 400, 12
    X = rng.normal(1.0, 0.6, size=(n, m)).astype(np.float32)
    b = np.array(["1" if i < 200 else "2" for i in range(n)])
    X[b == "2"] = X[b == "2"] * 1.25 + 0.5
    ctrl = np.where((np.arange(n) % 4) == 0, 1, 0)
    lin = np.array([True] * 8 + [False] * 4)
    y1 = fit_cyto_anchor_spline(X, b, is_control=ctrl, lineage_mask=lin, seed=42)
    y2 = fit_cyto_anchor_spline(X, b, is_control=ctrl, lineage_mask=lin, seed=42)
    assert y1.shape == (n, m)
    assert np.isfinite(y1).all()
    assert float(np.abs(y1 - y2).max()) == 0.0


def test_platform_nb_deconv_determinism():
    rng = np.random.RandomState(4)
    n_ref, n_spots, g, k = 300, 40, 120, 4
    ct_names = [f"CT{i}" for i in range(k)]
    ct = np.array([ct_names[i % k] for i in range(n_ref)])
    # Distinct cell-type expression profiles
    base = rng.uniform(0.2, 5.0, size=(k, g))
    X_ref = sp.csr_matrix(rng.poisson(base[np.arange(n_ref) % k]).astype(np.float32))
    P_true = rng.dirichlet(np.ones(k), size=n_spots)
    X_sp = sp.csr_matrix(rng.poisson(15.0 * (P_true @ base)).astype(np.float32))
    p1 = fit_platform_nb_deconv(X_ref, ct, ct_names, X_sp, seed=0)
    p2 = fit_platform_nb_deconv(X_ref, ct, ct_names, X_sp, seed=0)
    assert p1.shape == (n_spots, k)
    assert np.isfinite(p1).all()
    assert float(np.abs(p1.sum(axis=1) - 1.0).max()) < 1e-6
    assert float(np.abs(p1 - p2).max()) == 0.0


def test_spectral_copula_grn_determinism_and_sign():
    import anndata as ad
    import pandas as pd

    rng = np.random.RandomState(5)
    n, n_tfs, g = 240, 12, 50
    X = rng.normal(0.0, 1.0, size=(n, g)).astype(np.float32)
    # Inject strong positive TF0 -> G15 and negative TF1 -> G16 causal edges
    X[:, 15] = 2.0 * X[:, 0] + 0.3 * rng.normal(size=n).astype(np.float32)
    X[:, 16] = -2.0 * X[:, 1] + 0.3 * rng.normal(size=n).astype(np.float32)
    genes = [f"TF{i}" for i in range(n_tfs)] + [f"G{i}" for i in range(n_tfs, g)]
    adata = ad.AnnData(X=X, var=pd.DataFrame(index=genes))
    adata.layers["lognorm"] = X
    tf_all = np.array(genes[:n_tfs])
    n1 = infer_spectral_copula_grn(adata, tf_all, max_n_links=300, seed=0)
    n2 = infer_spectral_copula_grn(adata, tf_all, max_n_links=300, seed=0)
    assert len(n1) == 300
    assert (n1["source"].values == n2["source"].values).all()
    assert (n1["target"].values == n2["target"].values).all()
    assert float(np.abs(n1["weight"].values - n2["weight"].values).max()) == 0.0
    pos_w = n1[(n1["source"] == "TF0") & (n1["target"] == "G15")]["weight"].values
    neg_w = n1[(n1["source"] == "TF1") & (n1["target"] == "G16")]["weight"].values
    assert len(pos_w) == 1 and pos_w[0] > 0.0
    assert len(neg_w) == 1 and neg_w[0] < 0.0
