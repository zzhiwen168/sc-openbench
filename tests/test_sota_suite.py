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
from core.label_projection_joint_scanvi import (
    _adaptive_knn_probs,
    _build_query_smooth_graph,
    _select_hvg_plus_rare_markers,
)
from core.perturbation_power_tensor_chem import PowerTensorChemPP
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


def test_joint_scanvi_pro_helpers_determinism():
    import anndata as ad
    import pandas as pd

    rng = np.random.RandomState(6)
    n_ref, n_qry, g = 240, 60, 80
    X = rng.poisson(1.0, size=(n_ref, g)).astype(np.float32)
    labels = np.array(["A"] * 120 + ["B"] * 110 + ["RareC"] * 10)
    # Inject strong marker at gene 79 strictly for RareC (outside top-30 HVGs)
    X[labels == "RareC", 79] = 15.0
    hvg = np.zeros(g, dtype=bool)
    hvg[:30] = True
    ad_tr = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"label": labels, "batch": ["b0"] * n_ref}),
        var=pd.DataFrame({"hvg": hvg, "hvg_score": np.arange(g, 0, -1, dtype=np.float32)}),
    )
    ad_tr.layers["normalized"] = sp.csr_matrix(np.log1p(X))
    sel = _select_hvg_plus_rare_markers(ad_tr, max_extra=15)
    assert 79 in sel and len(sel) >= 31

    Z_ref = rng.normal(size=(n_ref, 16)).astype(np.float32)
    Z_qry = rng.normal(size=(n_qry, 16)).astype(np.float32)
    y_idx = np.array([0] * 120 + [1] * 110 + [2] * 10, dtype=np.int64)
    p1 = _adaptive_knn_probs(Z_ref, y_idx, Z_qry, n_cls=3, k=15)
    p2 = _adaptive_knn_probs(Z_ref, y_idx, Z_qry, n_cls=3, k=15)
    assert p1.shape == (n_qry, 3)
    assert float(np.abs(p1.sum(axis=1) - 1.0).max()) < 1e-6
    assert float(np.abs(p1 - p2).max()) == 0.0

    b_q = np.array(["qb0"] * 30 + ["qb1"] * 30)
    W1 = _build_query_smooth_graph(Z_qry, b_q, k=8)
    W2 = _build_query_smooth_graph(Z_qry, b_q, k=8)
    assert float(np.abs((W1 - W2).toarray()).max()) == 0.0


def test_power_tensor_chem_determinism_and_shape():
    import anndata as ad
    import pandas as pd
    import torch

    torch.set_num_threads(1)
    rng = np.random.RandomState(7)
    train_cts = ["NK", "T"]
    test_cts = ["B", "Myeloid"]
    drugs = [f"D{i}" for i in range(20)]
    smiles_pool = [
        "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "c1ccc2c(c1)ccc3ccccc23",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Clc1ccc(C(c2ccc(Cl)cc2)C(Cl)(Cl)Cl)cc1",
    ]
    g = 40
    ct_eff = {c: rng.normal(0.0, 0.5, size=g) for c in train_cts + test_cts}
    sm_eff = {d: rng.normal(0.0, 0.8, size=g) for d in drugs}

    rows_x, rows_lfc, obs_rows = [], [], []
    for ct in train_cts:
        for i, d in enumerate(drugs):
            y = np.clip(ct_eff[ct] + sm_eff[d] + 0.1 * rng.normal(size=g), -4.0, 4.0)
            rows_x.append(y)
            rows_lfc.append(0.5 * y)
            obs_rows.append({"cell_type": ct, "sm_name": d, "SMILES": smiles_pool[i % len(smiles_pool)]})
    # Anchors (first 8 drugs observed in test_cts)
    for ct in test_cts:
        for i, d in enumerate(drugs[:8]):
            y = np.clip(ct_eff[ct] + sm_eff[d] + 0.1 * rng.normal(size=g), -4.0, 4.0)
            rows_x.append(y)
            rows_lfc.append(0.5 * y)
            obs_rows.append({"cell_type": ct, "sm_name": d, "SMILES": smiles_pool[i % len(smiles_pool)]})

    obs_df = pd.DataFrame(obs_rows)
    de_tr = ad.AnnData(
        X=np.vstack(rows_x).astype(np.float32),
        obs=obs_df,
        var=pd.DataFrame(index=[f"G{i}" for i in range(g)]),
        uns={"dataset_id": "synth_perturb"},
    )
    de_tr.layers["clipped_sign_log10_pval"] = np.vstack(rows_x).astype(np.float32)
    de_tr.layers["logFC"] = np.vstack(rows_lfc).astype(np.float32)

    id_rows = [{"id": k, "cell_type": ct, "sm_name": d} for k, (ct, d) in enumerate((c, d) for c in test_cts for d in drugs[8:])]
    id_map = pd.DataFrame(id_rows)

    m1 = PowerTensorChemPP(n_pca=10, n_mlp_seeds=1, mlp_epochs=12, use_pseudolabel=True, seed=0)
    m1.device = "cpu"
    m2 = PowerTensorChemPP(n_pca=10, n_mlp_seeds=1, mlp_epochs=12, use_pseudolabel=True, seed=0)
    m2.device = "cpu"
    p1 = m1.fit_predict(de_tr, id_map)
    p2 = m2.fit_predict(de_tr, id_map)
    assert p1.shape == (len(id_map), g)
    assert np.isfinite(p1).all()
    assert float(p1.min()) >= -4.0 and float(p1.max()) <= 4.0
    assert float(np.abs(p1 - p2).max()) < 5e-4
