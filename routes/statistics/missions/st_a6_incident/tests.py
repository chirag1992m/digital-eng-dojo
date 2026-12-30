import numpy as np


def test_estimate_ppv_base_rate(m):
    """estimate_ppv accounts for (1 - prior) in the false-positive rate"""
    got = m.estimate_ppv(0.01, 0.95, 0.95)
    want = (0.01 * 0.95) / (0.01 * 0.95 + 0.99 * 0.05)
    assert abs(got - want) < 1e-9, f"at 1% fraud rate expected PPV {want:.4f}, got {got:.4f} (did prior cancel out?)"
    low = m.estimate_ppv(0.002, 0.95, 0.95)
    assert low < 0.05, f"at 0.2% fraud rate PPV must be < 5%, got {100 * low:.1f}%"


def test_streaming_variance_large_offset(m):
    """streaming_variance avoids catastrophic cancellation on 1e9-shifted telemetry"""
    rng = np.random.default_rng(17)
    base = rng.normal(0.0, 1.0, size=1000)
    true_var = float(np.var(base, ddof=1))
    got = m.streaming_variance(1e9 + base)
    assert got > 0.0, f"variance came back non-positive ({got}) due to floating-point cancellation"
    assert abs(got - true_var) < 1e-6, f"expected {true_var:.6f} on 1e9-shifted stream, got {got:.6f}"


def test_overall_conversion_rate_weighted(m):
    """overall_conversion_rate takes ratio of sums, not unweighted mean of segment rates"""
    conversions = np.array([1200, 800, 180, 140])
    visits = np.array([100_000, 50_000, 1_000, 500])
    want = float(np.sum(conversions) / np.sum(visits))
    got = m.overall_conversion_rate(conversions, visits)
    assert abs(got - want) < 1e-10, f"expected weighted rate {100 * want:.2f}%, got {100 * got:.2f}% (never average ratios!)"


def test_equal_segments_and_small_offset(m):
    """all three functions agree on simple balanced inputs"""
    assert abs(m.estimate_ppv(0.5, 0.9, 0.8) - (0.45 / 0.55)) < 1e-10
    assert abs(m.streaming_variance([1.0, 2.0, 3.0, 4.0, 5.0]) - 2.5) < 1e-10
    assert abs(m.overall_conversion_rate([10, 20], [100, 100]) - 0.15) < 1e-10
