import math
import numpy as np


def test_clt_z_scores(m):
    """clt_z_scores standardizes row means by sigma / sqrt(n)"""
    samples = np.array([[2.0, 4.0, 6.0, 8.0], [1.0, 1.0, 1.0, 1.0]])
    z = m.clt_z_scores(samples, mu=3.0, sigma=2.0)
    # n=4 -> se = 2/2 = 1; row means are 5.0 and 1.0 -> z = [2.0, -2.0]
    assert z.shape == (2,)
    assert np.allclose(z, [2.0, -2.0], atol=1e-12), f"expected [2, -2], got {z}"


def test_ks_distance_both_jump_sides(m):
    """ks_distance_to_normal checks both upper (i/m - Phi) and lower (Phi - (i-1)/m) sides"""
    # Single point at z = 2.0: Phi(2) ~= 0.97725.
    # Upper side: 1 - Phi(2) ~= 0.02275; lower side: Phi(2) - 0 ~= 0.97725!
    d = m.ks_distance_to_normal(np.array([2.0]))
    assert abs(d - 0.977249868) < 1e-6, f"single point at z=2 should give KS ~= 0.97725 (lower side!), got {d:.6f}"
    # Exact standard normal draw should have tiny KS distance
    rng = np.random.default_rng(0)
    z = rng.standard_normal(4000)
    d_norm = m.ks_distance_to_normal(z)
    assert d_norm < 0.03, f"standard normal sample of 4000 had unexpectedly large KS = {d_norm:.4f}"


def test_hoeffding_bound(m):
    """hoeffding_bound matches 2 * exp(-2 n eps^2 / (b - a)^2) and clamps to 1"""
    got = m.hoeffding_bound(200, 0.1, a=0.0, b=1.0)
    want = 2.0 * math.exp(-4.0)
    assert abs(got - want) < 1e-12, f"expected {want:.8f}, got {got:.8f}"
    clamped = m.hoeffding_bound(5, 0.05, a=0.0, b=1.0)
    assert clamped == 1.0, f"probabilities cannot exceed 1.0, got {clamped}"
    scaled = m.hoeffding_bound(100, 0.5, a=-1.0, b=1.0)
    want_scaled = 2.0 * math.exp(-2.0 * 100 * 0.25 / 4.0)
    assert abs(scaled - want_scaled) < 1e-12, "check the (b - a)^2 denominator"


def test_chebyshev_bound(m):
    """chebyshev_bound matches var / (n * eps^2) and clamps to 1"""
    got = m.chebyshev_bound(200, 0.1, var=0.25)
    assert abs(got - 0.125) < 1e-12, f"expected 0.125, got {got}"
    assert m.chebyshev_bound(2, 0.1, var=0.25) == 1.0
    arr = m.chebyshev_bound(np.array([100, 200]), 0.1, var=0.25)
    assert np.allclose(arr, [0.25, 0.125], atol=1e-12)
