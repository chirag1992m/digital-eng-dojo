import math
import numpy as np


def test_welford_exact_moments(m):
    """WelfordStats matches exact two-pass mean, variance, skewness, and excess kurtosis"""
    rng = np.random.default_rng(42)
    x = rng.exponential(scale=2.5, size=500)
    ws = m.WelfordStats()
    ws.update_batch(x)
    mu = float(np.mean(x))
    dx = x - mu
    var = float(np.sum(dx ** 2) / (len(x) - 1))
    m2 = float(np.mean(dx ** 2))
    skew = float(np.mean(dx ** 3) / (m2 ** 1.5))
    kurt = float(np.mean(dx ** 4) / (m2 ** 2) - 3.0)
    assert ws.n == len(x)
    assert abs(ws.mean - mu) < 1e-10, f"mean mismatch: {ws.mean} vs {mu}"
    assert abs(ws.variance(ddof=1) - var) < 1e-10, f"variance mismatch: {ws.variance()} vs {var}"
    assert abs(ws.skewness() - skew) < 1e-9, f"skewness mismatch: {ws.skewness()} vs {skew}"
    assert abs(ws.kurtosis(excess=True) - kurt) < 1e-9, f"excess kurtosis mismatch: {ws.kurtosis()} vs {kurt}"
    assert abs(ws.kurtosis(excess=False) - (kurt + 3.0)) < 1e-9


def test_welford_shift_invariance(m):
    """WelfordStats avoids catastrophic cancellation on 1e9-shifted data"""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=1000)
    shifted = 1e9 + base
    ws = m.WelfordStats()
    ws.update_batch(shifted)
    true_var = float(np.var(base, ddof=1))
    assert abs(ws.variance() - true_var) < 1e-6, f"cancellation error: got {ws.variance()}, true {true_var}"
    assert abs((ws.mean - 1e9) - float(np.mean(base))) < 1e-6


def test_welford_constant_stream(m):
    """WelfordStats handles zero-variance constant streams cleanly"""
    ws = m.WelfordStats()
    ws.update_batch([5.0] * 10)
    assert ws.variance() == 0.0
    assert ws.skewness() == 0.0
    assert ws.kurtosis() == 0.0


def test_trimmed_mean(m):
    """trimmed_mean discards symmetric tails and resists extreme outliers"""
    x = np.array([-1e9, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1e9])
    got = m.trimmed_mean(x, proportion=0.1)
    assert abs(got - 4.5) < 1e-10, f"expected 4.5 after trimming extremes, got {got}"
    got0 = m.trimmed_mean([2.0, 4.0, 6.0], proportion=0.0)
    assert abs(got0 - 4.0) < 1e-10


def test_median_of_means(m):
    """median_of_means stays accurate even when multiple huge outliers corrupt the sample mean"""
    rng = np.random.default_rng(11)
    x = rng.normal(10.0, 1.0, size=220)
    x[3] = 1e8
    x[77] = -1e8
    x[155] = 5e7
    got = m.median_of_means(x, num_blocks=11)
    assert abs(got - 10.0) < 0.35, f"median_of_means was corrupted by 3 outliers: got {got:.3f}"
    assert abs(m.median_of_means([7.0] * 15, num_blocks=5) - 7.0) < 1e-12
