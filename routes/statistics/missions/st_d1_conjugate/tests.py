import numpy as np


def test_beta_binomial_exact_and_sequential(m):
    """Beta-Binomial update computes exact posterior and is invariant to sequential batching"""
    a, b, mean, (lo, hi) = m.beta_binomial_update(2.0, 3.0, 7, 10)
    assert abs(a - 9.0) < 1e-9 and abs(b - 6.0) < 1e-9, f"expected Beta(9, 6), got Beta({a}, {b})"
    assert abs(mean - 9.0 / 15.0) < 1e-9, f"expected mean 0.6, got {mean}"
    assert 0.30 < lo < mean < hi < 0.85, f"95% CI ({lo:.3f}, {hi:.3f}) should bracket mean {mean:.3f}"
    # Sequential invariance: (4 of 6) then (3 of 4) == (7 of 10)
    a1, b1, _, _ = m.beta_binomial_update(2.0, 3.0, 4, 6)
    a2, b2, mean2, ci2 = m.beta_binomial_update(a1, b1, 3, 4)
    assert abs(a2 - a) < 1e-9 and abs(b2 - b) < 1e-9 and abs(mean2 - mean) < 1e-9
    assert abs(ci2[0] - lo) < 1e-8 and abs(ci2[1] - hi) < 1e-8


def test_gamma_poisson_update(m):
    """Gamma-Poisson update adds total counts to shape and sample count to rate"""
    counts = np.array([3, 5, 2, 6, 4])
    sh, rt, mean = m.gamma_poisson_update(2.0, 1.0, counts)
    assert abs(sh - 22.0) < 1e-9, f"expected shape 22, got {sh}"
    assert abs(rt - 6.0) < 1e-9, f"expected rate 6, got {rt}"
    assert abs(mean - 22.0 / 6.0) < 1e-9, f"expected mean {22/6:.4f}, got {mean}"
    # Sequential invariance
    s1, r1, _ = m.gamma_poisson_update(2.0, 1.0, counts[:2])
    s2, r2, m2 = m.gamma_poisson_update(s1, r1, counts[2:])
    assert abs(s2 - sh) < 1e-9 and abs(r2 - rt) < 1e-9 and abs(m2 - mean) < 1e-9


def test_normal_normal_precision_weighting(m):
    """Normal-Normal posterior mean is precision-weighted and matches sequential updating"""
    # Equal prior variance and single observation variance => exact midpoint, half variance
    mu_p, var_p = m.normal_normal_update(0.0, 4.0, [10.0], 4.0)
    assert abs(mu_p - 5.0) < 1e-9, f"expected midpoint 5.0, got {mu_p}"
    assert abs(var_p - 2.0) < 1e-9, f"expected variance 2.0, got {var_p}"
    # Multi-observation batch vs sequential split
    x = np.array([2.5, 4.1, 3.8, 5.2, 4.4, 3.9])
    mu_all, var_all = m.normal_normal_update(1.0, 2.0, x, 1.5)
    mu_1, var_1 = m.normal_normal_update(1.0, 2.0, x[:3], 1.5)
    mu_2, var_2 = m.normal_normal_update(mu_1, var_1, x[3:], 1.5)
    assert abs(mu_2 - mu_all) < 1e-9 and abs(var_2 - var_all) < 1e-9, "sequential Normal-Normal update must match batch update"
    assert var_all < 2.0, "observing data must reduce posterior variance"


def test_beta_binomial_predictive(m):
    """Posterior predictive sums to 1, matches Laplace succession, and is wider than plug-in Binomial"""
    # Laplace rule of succession: Beta(1, 1) + 5/5 => Beta(6, 1) => P(next=1) = 6/7
    p1 = m.beta_binomial_predictive(6.0, 1.0, 1, 1)
    assert abs(p1 - 6.0 / 7.0) < 1e-9, f"Laplace succession should give 6/7 ({6/7:.5f}), got {p1:.5f}"
    # Full distribution over n_new = 10 sums to 1 and P(k=10) = 6/16
    probs = np.array([m.beta_binomial_predictive(6.0, 1.0, 10, k) for k in range(11)])
    assert abs(probs.sum() - 1.0) < 1e-9, f"predictive probabilities sum to {probs.sum():.6f}, expected 1.0"
    assert abs(probs[10] - 6.0 / 16.0) < 1e-9, f"P(k=10 | Beta(6,1)) should be 6/16 = 0.375, got {probs[10]:.6f}"
    # Overdispersion vs plug-in Binomial at posterior mean p_bar = 6/7
    ks = np.arange(11, dtype=np.float64)
    mean_bb = float(np.sum(ks * probs))
    var_bb = float(np.sum(((ks - mean_bb) ** 2) * probs))
    p_bar = 6.0 / 7.0
    var_bin = 10.0 * p_bar * (1.0 - p_bar)
    assert var_bb > var_bin * 1.5, f"Beta-Binomial variance ({var_bb:.3f}) should exceed plug-in Binomial ({var_bin:.3f})"
