import numpy as np


def test_forecaster_no_future_leakage(m):
    """evaluate_ar_forecaster fits strictly on the first 80% (perturbing the future tail leaves weights unchanged)"""
    rng = np.random.default_rng(12)
    s1 = np.cumsum(rng.normal(0.0, 1.0, size=300))
    s2 = s1.copy()
    s2[250:] += 50.0 * np.sin(np.arange(50))

    _, c1, b1 = m.evaluate_ar_forecaster(s1, p=4, train_frac=0.8, seed=0)
    _, c2, b2 = m.evaluate_ar_forecaster(s2, p=4, train_frac=0.8, seed=0)
    assert np.allclose(c1, c2, atol=1e-10) and abs(b1 - b2) < 1e-10, (
        "Altering the last 20% of the series changed the fitted AR weights—future timestamps leaked into training!"
    )


def test_forecaster_chronological_r2(m):
    """evaluate_ar_forecaster does not inflate R^2 when the future regime shifts"""
    rng = np.random.default_rng(3)
    # Train regime: AR(1) phi=0.8; future test regime: independent white noise around +15
    x = np.zeros(300)
    for t in range(1, 240):
        x[t] = 0.8 * x[t - 1] + rng.normal(0.0, 1.0)
    x[240:] = 15.0 + rng.normal(0.0, 1.0, size=60)
    r2, _, _ = m.evaluate_ar_forecaster(x, p=3, train_frac=0.8, seed=0)
    assert r2 < 0.25, f"reported R² = {r2:.3f} on an unforecastable shifted test tail (random shuffling inflates this > 0.9)"


def test_correlation_rejects_spurious_keeps_real(m):
    """check_series_correlation rejects independent random walks while detecting true co-movement"""
    rng = np.random.default_rng(77)
    # Find a seed pair with high raw level correlation (> 0.75)
    high_raw = []
    for s in range(30):
        r = np.random.default_rng(s)
        a = np.cumsum(r.normal(0.0, 1.0, size=300))
        b = np.cumsum(r.normal(0.0, 1.0, size=300))
        if abs(np.corrcoef(a, b)[0, 1]) > 0.75:
            high_raw.append((a, b))
            break
    assert high_raw, "internal setup check"
    a, b = high_raw[0]
    got_spurious = abs(m.check_series_correlation(a, b))
    assert got_spurious < 0.25, f"independent random walks gave |r| = {got_spurious:.3f}; difference before correlating!"

    # Genuinely correlated innovations must still be detected
    dx = rng.normal(0.0, 1.0, size=300)
    dy = 0.8 * dx + 0.6 * rng.normal(0.0, 1.0, size=300)
    got_real = m.check_series_correlation(np.cumsum(dx), np.cumsum(dy))
    assert got_real > 0.65, f"genuinely correlated random walks gave r = {got_real:.3f}, expected > 0.65"


def test_ucb_explores_unlucky_arm(m):
    """ucb_select_arm uses per-arm counts so an arm that started with 0 reward gets re-explored"""
    # Arm 0 was pulled 50 times (mean 0.50); Arm 1 was pulled once and unluckily got 0.0
    rewards_sum = np.array([25.0, 0.0])
    counts = np.array([50.0, 1.0])
    arm = m.ucb_select_arm(rewards_sum, counts, t=51, c=1.414)
    assert arm == 1, (
        f"chose arm {arm} instead of under-explored arm 1 (n=1 vs n=50). Check the denominator of the UCB exploration bonus!"
    )
