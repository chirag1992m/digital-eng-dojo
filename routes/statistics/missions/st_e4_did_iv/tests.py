import numpy as np


def test_did_estimate_exact(m):
    """did_estimate recovers exact 2x2 lift and four-cell standard error"""
    rng = np.random.default_rng(0)
    n = 300
    cp0 = rng.normal(10.0, 2.0, size=n)
    cp1 = rng.normal(11.5, 2.0, size=n)   # +1.5 common time shock
    tp0 = rng.normal(14.0, 2.0, size=n)   # +4.0 baseline group difference
    tp1 = rng.normal(18.0, 2.0, size=n)   # +1.5 time shock + 2.5 causal lift
    est, se = m.did_estimate(tp0, tp1, cp0, cp1)
    want_est = (np.mean(tp1) - np.mean(tp0)) - (np.mean(cp1) - np.mean(cp0))
    want_se = np.sqrt(sum(np.var(a, ddof=1) / n for a in (tp0, tp1, cp0, cp1)))
    assert abs(est - want_est) < 1e-10, f"DiD estimate mismatch: {est} vs {want_est}"
    assert abs(se - want_se) < 1e-10, f"DiD SE mismatch: {se} vs {want_se}"
    assert abs(est - 2.5) < 0.8, f"expected DiD estimate near 2.5, got {est:.3f}"


def test_parallel_trends_check(m):
    """parallel_trends_check accepts flat pre-trends and rejects diverging pre-trends"""
    t = np.arange(8, dtype=np.float64)
    ctrl = 10.0 + 0.5 * t
    jitter = np.array([0.04, -0.05, 0.03, -0.02, -0.03, 0.03, 0.0, 0.0])
    treat_ok = ctrl + 3.0 + jitter
    slope_ok, p_ok = m.parallel_trends_check(treat_ok, ctrl, pre_len=6)
    assert abs(slope_ok) < 0.05 and p_ok > 0.2, f"flat pre-trend should pass: slope={slope_ok:.3f}, p={p_ok:.3f}"

    treat_bad = ctrl + 3.0 + 0.7 * t + jitter
    slope_bad, p_bad = m.parallel_trends_check(treat_bad, ctrl, pre_len=6)
    assert abs(slope_bad - 0.7) < 0.05 and p_bad < 0.001, f"diverging pre-trend must be flagged: slope={slope_bad:.3f}, p={p_bad:.4f}"


def test_iv_2sls_wald_and_controls(m):
    """iv_2sls matches the exact Wald ratio without controls and removes unobserved confounding with controls"""
    rng = np.random.default_rng(2)
    n = 4000
    U = rng.normal(size=n)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float64)
    D = 0.8 * Z + 0.9 * U + rng.normal(0.0, 0.6, size=n)
    Y = 1.0 + 1.5 * D + 1.8 * U + rng.normal(0.0, 0.8, size=n)

    beta_iv, se_iv, f_stat = m.iv_2sls(Y, D, Z)
    wald = np.cov(Y, Z, ddof=1)[0, 1] / np.cov(D, Z, ddof=1)[0, 1]
    assert abs(beta_iv - wald) < 1e-8, f"single-instrument 2SLS must equal Wald ratio: {beta_iv} vs {wald}"
    assert abs(beta_iv - 1.5) < 0.3, f"2SLS should recover true effect 1.5, got {beta_iv:.3f}"
    assert f_stat > 200.0, f"strong instrument should have large F, got {f_stat:.1f}"
    assert 0.02 < se_iv < 0.2, f"unexpected 2SLS SE: {se_iv:.4f}"

    # Verify residuals use actual D, not D_hat (critical 2SLS distinction!)
    W2 = np.column_stack([np.ones(n), np.poly1d(np.polyfit(Z, D, 1))(Z)])
    theta = np.linalg.lstsq(W2, Y, rcond=None)[0]
    wrong_resid = Y - W2 @ theta
    wrong_se = np.sqrt((np.sum(wrong_resid ** 2) / (n - 2)) * np.linalg.inv(W2.T @ W2)[-1, -1])
    assert abs(se_iv - wrong_se) > 0.01, "2SLS SE must use residuals from actual d, not stage-1 predicted d_hat"

    # With exogenous controls X
    X = rng.normal(size=(n, 2))
    Y_x = Y + 0.7 * X[:, 0] - 0.4 * X[:, 1]
    beta_x, se_x, f_x = m.iv_2sls(Y_x, D, Z, X=X)
    assert abs(beta_x - 1.5) < 0.3 and f_x > 200.0 and se_x > 0
