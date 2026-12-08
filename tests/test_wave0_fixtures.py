"""Wave 0 unit fixtures verifying exact metric parity and upstream bug proofs."""
import math
import sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.metrics_audit import chunked_axis_spearman, denoising_poisson_dual


def test_denoising_poisson_directionality_and_v2_bug():
    y = np.array([[4.0, 0.0, 4.0, 0.0]])
    # Set train_sum == target_sum so scaling factor is 1.0
    t_sum = float(y.sum())
    r1 = denoising_poisson_dual(y, np.array([[1.0, 0.0, 1.0, 0.0]]), train_sum=t_sum)
    r4 = denoising_poisson_dual(y, np.array([[4.0, 0.0, 4.0, 0.0]]), train_sum=t_sum)
    r8 = denoising_poisson_dual(y, np.array([[8.0, 0.0, 8.0, 0.0]]), train_sum=t_sum)

    # True Poisson NLL and Deviance MUST strictly prefer mu=4 over mu=1 and mu=8
    assert r4["true_poisson_nll"] < r1["true_poisson_nll"]
    assert r4["true_poisson_nll"] < r8["true_poisson_nll"]
    assert r4["poisson_deviance"] < 1e-9
    assert r4["poisson_deviance"] < r1["poisson_deviance"]
    assert r4["poisson_deviance"] < r8["poisson_deviance"]

    # Confirm upstream v2 arg-order bug prefers mu=8 over true mu=4
    assert r8["v2_upstream_buggy_raw"] < r4["v2_upstream_buggy_raw"]

    # Zero-value stability
    rz = denoising_poisson_dual(np.array([[0.0]]), np.array([[0.0]]), train_sum=1.0)
    assert math.isfinite(rz["true_poisson_nll"])


def test_spearman_ties_constant_nan_parity():
    yt = np.array([
        [0.0, 0.0, 1.0, 2.0, 2.0, 5.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.0, 2.0, 1.0, 3.0, 0.0, 4.0],
    ])
    yp = np.array([
        [0.0, 0.0, 1.5, 2.0, 2.0, 6.0],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [np.nan, 2.1, 0.9, 3.2, np.inf, 4.5],
    ])
    got = chunked_axis_spearman(yt, yp, axis=1, chunk_size=2)
    ref0 = float(spearmanr(yt[0], yp[0]).statistic)
    ref2 = float(spearmanr(yt[2], np.where(np.isfinite(yp[2]), yp[2], 0.0)).statistic)
    assert np.allclose(got, [ref0, 0.0, ref2], atol=1e-12)


if __name__ == "__main__":
    test_denoising_poisson_directionality_and_v2_bug()
    test_spearman_ties_constant_nan_parity()
    print("ALL WAVE0 FIXTURE TESTS PASSED!")
