import math
import numpy as np


def test_pearson_and_monotonic_rank(m):
    """Pearson sees linearity; Spearman and Kendall capture any strictly increasing transform"""
    x = np.linspace(0.0, 2.0, 40)
    y_lin = 3.0 * x - 1.0
    assert abs(m.pearson_r(x, y_lin) - 1.0) < 1e-12
    assert abs(m.pearson_r(x, -y_lin) + 1.0) < 1e-12

    y_exp = np.exp(4.0 * x)
    pr = m.pearson_r(x, y_exp)
    sr = m.spearman_rho(x, y_exp)
    kt = m.kendall_tau(x, y_exp)
    assert pr < 0.85, f"Pearson should drop on exp(4x), got {pr}"
    assert abs(sr - 1.0) < 1e-12, f"Spearman must be 1.0 on monotone exp(4x), got {sr}"
    assert abs(kt - 1.0) < 1e-12, f"Kendall must be 1.0 on monotone exp(4x), got {kt}"


def test_ties_spearman_and_kendall_tau_b(m):
    """Spearman and Kendall tau-b handle ties exactly"""
    x = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    y = np.array([1.0, 1.0, 3.0, 2.0, 4.0])
    # Exact pairs (10 total):
    # (0,1): dx=1, dy=0 -> Ty
    # (0,2): +,+ -> C; (0,3): +,+ -> C; (0,4): +,+ -> C
    # (1,2): dx=0, dy=2 -> Tx
    # (1,3): +,+ -> C; (1,4): +,+ -> C
    # (2,3): +,- -> D; (2,4): +,+ -> C
    # (3,4): +,+ -> C
    # C=7, D=1, Tx=1, Ty=1 -> tau_b = 6 / sqrt(9 * 9) = 6/9 = 2/3
    want_tau = 6.0 / 9.0
    got_tau = m.kendall_tau(x, y)
    assert abs(got_tau - want_tau) < 1e-12, f"Kendall tau-b with ties: expected {want_tau:.6f}, got {got_tau:.6f}"
    # Spearman on average ranks: rx=[1, 2.5, 2.5, 4, 5], ry=[1.5, 1.5, 4, 3, 5]
    rx = np.array([1.0, 2.5, 2.5, 4.0, 5.0])
    ry = np.array([1.5, 1.5, 4.0, 3.0, 5.0])
    want_sp = float(np.corrcoef(rx, ry)[0, 1])
    assert abs(m.spearman_rho(x, y) - want_sp) < 1e-12


def test_upper_tail_dependence(m):
    """upper_tail_dependence equals 1 for comonotonic, ~1-q for independent, and higher for t-copula"""
    rng = np.random.default_rng(123)
    x = rng.normal(size=4000)
    assert abs(m.upper_tail_dependence(x, 2.0 * x + 5.0, q=0.95) - 1.0) < 1e-12
    assert abs(m.upper_tail_dependence(x, -x, q=0.95) - 0.0) < 1e-12
    y_ind = rng.normal(size=4000)
    lam_ind = m.upper_tail_dependence(x, y_ind, q=0.90)
    assert 0.04 < lam_ind < 0.16, f"independent upper tail at q=0.90 should be ~0.10, got {lam_ind:.3f}"
