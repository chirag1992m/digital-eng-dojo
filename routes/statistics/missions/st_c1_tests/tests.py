import math
import numpy as np


def test_welch_exact(m):
    """Welch's t-test matches analytical t, Welch-Satterthwaite df, and p-value"""
    a = np.array([10.0, 12.0, 14.0, 16.0, 18.0])   # mean 14, var 10
    b = np.array([8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])  # mean 12.5, var 9.1667
    t, df, p = m.welch_ttest(a, b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    se2 = va / len(a) + vb / len(b)
    want_t = (np.mean(a) - np.mean(b)) / math.sqrt(se2)
    want_df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    assert abs(t - want_t) < 1e-6, f"t_stat={t:.6f}, expected {want_t:.6f}"
    assert abs(df - want_df) < 1e-5, f"df={df:.4f}, expected Welch-Satterthwaite df={want_df:.4f}"
    assert 0.35 < p < 0.45, f"two-sided p={p:.4f} out of expected range (~0.40)"


def test_welch_unequal_variances(m):
    """Welch df shrinks sharply when sample variances differ"""
    rng = np.random.default_rng(7)
    a = rng.normal(1.0, 5.0, size=10)
    b = rng.normal(0.0, 0.2, size=80)
    t, df, p = m.welch_ttest(a, b)
    assert df < 12.0, f"expected Welch df near na-1=9 when var(a) >> var(b), got {df:.2f}"
    assert 0.0 <= p <= 1.0, f"p-value must be in [0, 1], got {p}"


def test_permutation_properties(m):
    """Permutation test is deterministic, never returns 0, and separates real effects"""
    rng = np.random.default_rng(3)
    a = rng.normal(1.5, 1.0, size=25)
    b = rng.normal(0.0, 1.0, size=25)
    p1 = m.permutation_test(a, b, n_perm=400, seed=42)
    p2 = m.permutation_test(a, b, n_perm=400, seed=42)
    assert p1 == p2, "permutation_test must be deterministic for a fixed seed"
    assert abs(p1 - 1.0 / 401.0) < 1e-9 or p1 >= 1.0 / 401.0, f"expected Phipson-Smyth minimum 1/(n_perm+1), got {p1}"
    assert p1 < 0.01, f"large effect should have tiny permutation p-value, got {p1:.4f}"
    c = rng.normal(0.0, 1.0, size=30)
    d = rng.normal(0.0, 1.0, size=30)
    p_null = m.permutation_test(c, d, n_perm=400, seed=1)
    assert p_null > 0.05, f"null samples gave unexpectedly tiny p={p_null:.4f}"


def test_mann_whitney_and_ties(m):
    """Mann-Whitney U computes exact rank-sum U and applies tie correction"""
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([5.0, 6.0, 7.0, 8.0])
    u, p = m.mann_whitney_u(a, b)
    assert abs(u - 0.0) < 1e-9, f"when all a < b, U_a should be 0, got {u}"
    assert p < 0.05, f"completely separated groups should have small p, got {p:.4f}"

    # Heavy ties: tie correction substantially shrinks Var(U) and lowers p
    a_tie = np.array([0.0] * 25 + [1.0] * 15)
    b_tie = np.array([0.0] * 35 + [1.0] * 5)
    u_t, p_t = m.mann_whitney_u(a_tie, b_tie)
    assert abs(u_t - 1000.0) < 1e-6, f"expected U_a=1000.0 with average ranks, got {u_t}"
    # Uncorrected z would be ~1.92 (p ~ 0.054); tie-corrected z is ~2.58 (p ~ 0.0098)
    assert p_t < 0.02, f"expected tie-corrected p < 0.02 (~0.010), got {p_t:.4f}. Did you subtract the tie term?"


def test_required_sample_size(m):
    """required_sample_size matches the classic 16*(sigma/mde)^2 rule"""
    n1 = m.required_sample_size(0.25, 1.0, alpha=0.05, power=0.80)
    assert isinstance(n1, int), f"expected int, got {type(n1).__name__}"
    assert n1 == 252, f"for mde=0.25, sigma=1, alpha=0.05, power=0.80 expected 252 per arm, got {n1}"
    n2 = m.required_sample_size(0.50, 1.0, alpha=0.05, power=0.80)
    assert n2 == 63, f"doubling mde should cut sample size by 4x (expected 63), got {n2}"
    n3 = m.required_sample_size(0.25, 1.0, alpha=0.01, power=0.90)
    assert n3 > n1, "stricter alpha and higher power must require more samples"
