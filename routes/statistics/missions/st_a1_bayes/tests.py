import math
import numpy as np


def test_base_rate_ppv(m):
    """posterior matches exact Bayes' theorem at low and high prevalence"""
    p1 = m.posterior(0.005, 0.99, 0.01)
    want1 = (0.005 * 0.99) / (0.005 * 0.99 + 0.995 * 0.01)
    assert abs(p1 - want1) < 1e-10, f"at 0.5% prevalence expected {want1:.6f}, got {p1:.6f}"
    p2 = m.posterior(0.5, 0.9, 0.1)
    assert abs(p2 - 0.9) < 1e-10, f"at 50% prior expected 0.9, got {p2:.6f}"


def test_posterior_extremes_and_vector(m):
    """posterior handles 0/1 priors and NumPy array inputs"""
    assert m.posterior(0.0, 0.99, 0.01) == 0.0
    assert m.posterior(1.0, 0.99, 0.01) == 1.0
    priors = np.array([0.001, 0.01, 0.1])
    out = m.posterior(priors, 0.99, 0.01)
    want = (priors * 0.99) / (priors * 0.99 + (1.0 - priors) * 0.01)
    assert np.allclose(out, want, atol=1e-10), "array posterior did not match elementwise Bayes' rule"


def test_log_odds_sequential(m):
    """log_odds_update matches step-by-step Bayesian updating and handles empty evidence"""
    p0 = 0.005
    assert abs(m.log_odds_update(p0, []) - p0) < 1e-12, "empty evidence must return prior unchanged"
    lr_pos = 0.99 / 0.01
    lr_neg = 0.01 / 0.99
    step1 = m.posterior(p0, 0.99, 0.01)
    step2 = m.posterior(step1, 0.99, 0.01)
    got = m.log_odds_update(p0, [lr_pos, lr_pos])
    assert abs(got - step2) < 1e-10, f"two positives: expected {step2:.6f}, got {got:.6f}"
    cancel = m.log_odds_update(p0, [lr_pos, lr_neg])
    assert abs(cancel - p0) < 1e-10, "a positive followed by an exact inverse negative should recover the prior"


def test_log_odds_no_underflow(m):
    """log_odds_update stays finite across 400 strong likelihood ratios"""
    lrs = [0.2] * 250 + [5.0] * 250
    got = m.log_odds_update(0.3, lrs)
    assert math.isfinite(got) and abs(got - 0.3) < 1e-9, f"balanced 500-step log-odds drifted: got {got}"
    tiny = m.log_odds_update(0.5, [0.01] * 200)
    huge = m.log_odds_update(0.5, [100.0] * 200)
    assert math.isfinite(tiny) and (0.0 <= tiny < 1e-12)
    assert math.isfinite(huge) and abs(huge - 1.0) < 1e-12


def test_bayes_grid_basic_and_zeros(m):
    """bayes_grid normalizes discrete posteriors and ignores zero-prior/zero-likelihood hypotheses"""
    priors = np.array([0.2, 0.5, 0.3, 0.0])
    liks = np.array([0.1, 0.4, 0.0, 0.9])
    post = m.bayes_grid(priors, liks)
    want = np.array([0.02, 0.20, 0.0, 0.0]) / 0.22
    assert post.shape == (4,)
    assert abs(np.sum(post) - 1.0) < 1e-12, f"posterior must sum to 1, got {np.sum(post)}"
    assert np.allclose(post, want, atol=1e-12), f"expected {want}, got {post}"


def test_bayes_grid_underflow_stability(m):
    """bayes_grid survives 1e-200 * 1e-200 products that underflow in linear probability space"""
    priors = np.array([1e-200, 3e-200, 6e-200])
    liks = np.array([2e-200, 2e-200, 1e-200])
    post = m.bayes_grid(priors, liks)
    want = np.array([2.0, 6.0, 6.0]) / 14.0
    assert np.all(np.isfinite(post)), "bayes_grid produced NaN/Inf on tiny likelihoods — use logsumexp!"
    assert np.allclose(post, want, atol=1e-10), f"expected {want}, got {post}"
