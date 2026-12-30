import numpy as np
from stat_lab.datasets import make_eight_schools


def test_complete_pooling_eight_schools(m):
    """complete_pooling matches precision-weighted Eight Schools estimate (~7.69 ± 4.07)"""
    _, y, sigma = make_eight_schools()
    mu_hat, se_mu = m.complete_pooling(y, sigma)
    assert abs(mu_hat - 7.6856) < 1e-2, f"expected Eight Schools pooled mean ~7.69, got {mu_hat:.4f}"
    assert abs(se_mu - 4.0724) < 1e-2, f"expected pooled SE ~4.07, got {se_mu:.4f}"


def test_partial_pooling_limits(m):
    """partial_pooling_given_tau interpolates smoothly from complete pooling (tau=0) to no pooling (tau->inf)"""
    _, y, sigma = make_eight_schools()
    mu_pool, se_pool = m.complete_pooling(y, sigma)

    # tau = 0 => exact complete pooling
    mu0, v0, th0, sd0 = m.partial_pooling_given_tau(y, sigma, 0.0)
    assert abs(mu0 - mu_pool) < 1e-9 and abs(np.sqrt(v0) - se_pool) < 1e-9
    assert np.allclose(th0, mu_pool, atol=1e-9), "at tau=0 all theta_j must equal pooled mean"
    assert np.allclose(sd0, se_pool, atol=1e-9), "at tau=0 all theta_sds must equal pooled SE"

    # Huge tau => approaches no pooling
    _, _, th_big, sd_big = m.partial_pooling_given_tau(y, sigma, 1e5)
    assert np.allclose(th_big, y, atol=1e-3), "at huge tau, theta_means must approach raw y"
    assert np.allclose(sd_big, sigma, atol=1e-3), "at huge tau, theta_sds must approach sigma"

    # Intermediate tau => strict shrinkage toward mu_hat(tau)
    mu5, _, th5, sd5 = m.partial_pooling_given_tau(y, sigma, 5.0)
    for j in range(len(y)):
        lo, hi = min(y[j], mu5), max(y[j], mu5)
        assert lo - 1e-9 <= th5[j] <= hi + 1e-9, f"school {j} mean {th5[j]:.2f} not between y={y[j]} and mu={mu5:.2f}"
        assert sd5[j] < sigma[j], f"school {j} posterior SD {sd5[j]:.2f} should be smaller than raw sigma {sigma[j]}"


def test_marginal_log_prob_tau_peaks(m):
    """marginal_log_prob_tau prefers small tau for homogeneous data and large tau for spread-out groups"""
    # Nearly identical groups => tau = 0 should beat tau = 20
    y_hom = np.array([10.0, 10.5, 9.5, 10.2, 9.8])
    s_hom = np.full(5, 5.0)
    assert m.marginal_log_prob_tau(y_hom, s_hom, 0.5) > m.marginal_log_prob_tau(y_hom, s_hom, 20.0)

    # Widely separated precise groups => tau = 20 should beat tau = 1
    y_het = np.array([-30.0, -10.0, 10.0, 30.0])
    s_het = np.full(4, 1.0)
    assert m.marginal_log_prob_tau(y_het, s_het, 20.0) > m.marginal_log_prob_tau(y_het, s_het, 1.0)


def test_hierarchical_eight_schools(m):
    """Grid-integrated hierarchical posterior shrinks School A (+28 ± 15) down to ~+10–12"""
    _, y, sigma = make_eight_schools()
    tau_grid = np.linspace(0.0, 30.0, 301)
    w_tau, mu_post, theta_post, theta_sd = m.hierarchical_eight_schools(y, sigma, tau_grid)
    assert abs(float(np.sum(w_tau)) - 1.0) < 1e-9, "posterior weights over tau must sum to 1"
    assert 6.0 < mu_post < 10.0, f"Eight Schools global mu_post should be ~7.9, got {mu_post:.2f}"
    assert 9.0 < theta_post[0] < 13.5, f"School A (+28) should shrink to ~11.4, got {theta_post[0]:.2f}"
    assert np.all(theta_sd < sigma), "hierarchical posterior SDs must shrink below raw observation SDs"
    # Half-Cauchy prior_scale=5 should shrink School A slightly further toward mu
    _, _, theta_hc, _ = m.hierarchical_eight_schools(y, sigma, tau_grid, prior_scale=5.0)
    assert theta_hc[0] < theta_post[0], "half-Cauchy(5) prior on tau should increase shrinkage on School A"
