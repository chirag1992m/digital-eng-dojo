import numpy as np
from stat_lab.datasets import make_efron_morris_baseball


def test_james_stein_positive_part(m):
    """james_stein leaves k<=2 untouched, shrinks k>=3, and clamps negative factors to 0"""
    y2 = np.array([1.5, -0.8])
    assert np.allclose(m.james_stein(y2, 1.0), y2), "for k <= 2, James-Stein should return y unchanged"

    y5 = np.array([2.0, -1.0, 0.5, 1.5, -0.5])
    norm_sq = float(np.sum(y5 ** 2))
    want = (1.0 - 3.0 * 1.0 / norm_sq) * y5
    assert np.allclose(m.james_stein(y5, 1.0), want, atol=1e-12)

    y_small = np.array([0.2, -0.1, 0.1, -0.2, 0.1])
    assert np.allclose(m.james_stein(y_small, 1.0), np.zeros(5)), "positive-part must clamp shrinkage factor at 0"


def test_james_stein_grand_mean_baseball(m):
    """james_stein_grand_mean preserves grand mean and slashes MSE on Efron-Morris baseball"""
    y3 = np.array([1.0, 2.0, 3.0])
    assert np.allclose(m.james_stein_grand_mean(y3, 1.0), y3), "for k <= 3, grand-mean JS returns y unchanged"

    y_early, y_rest, n_ab = make_efron_morris_baseball()
    y_bar = float(np.mean(y_early))
    sigma2 = y_bar * (1.0 - y_bar) / n_ab
    js = m.james_stein_grand_mean(y_early, sigma2)
    assert abs(float(np.mean(js)) - y_bar) < 1e-12, "shrinkage toward grand mean must preserve the grand mean"
    mse_mle = float(np.mean((y_early - y_rest) ** 2))
    mse_js = float(np.mean((js - y_rest) ** 2))
    assert mse_js < 0.45 * mse_mle, f"expected JS MSE ({mse_js:.5f}) < 0.45 * MLE MSE ({mse_mle:.5f})"


def test_empirical_bayes_binomial(m):
    """empirical_bayes_binomial estimates Beta(alpha, beta) and shrinks noisy rates toward prior mean"""
    y_early, y_rest, n_ab = make_efron_morris_baseball()
    hits = np.round(y_early * n_ab)
    trials = np.full(len(hits), float(n_ab))
    res = m.empirical_bayes_binomial(hits, trials)
    assert res["alpha"] > 0.0 and res["beta"] > 0.0
    pm = res["posterior_mean"]
    assert pm.shape == y_early.shape
    assert np.std(pm) < np.std(y_early), "Empirical Bayes posterior means must shrink spread toward prior mean"
    mse_eb = float(np.mean((pm - y_rest) ** 2))
    mse_mle = float(np.mean((y_early - y_rest) ** 2))
    assert mse_eb < 0.45 * mse_mle, f"EB MSE {mse_eb:.5f} should beat raw MLE MSE {mse_mle:.5f}"

    # Varying trial sizes: smaller n (2/10 = 0.2) should shrink closer to mu=0.4 than larger n (20/100 = 0.2)
    res_var = m.empirical_bayes_binomial(np.array([4, 40, 2, 20, 6, 60]), np.array([10, 100, 10, 100, 10, 100]))
    mu = res_var["alpha"] / (res_var["alpha"] + res_var["beta"])
    assert abs(res_var["posterior_mean"][2] - mu) < abs(res_var["posterior_mean"][3] - mu), (
        "group with fewer trials (2/10) must shrink closer to the prior mean than 20/100"
    )
