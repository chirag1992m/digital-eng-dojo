import numpy as np


def test_stationary_asymmetric(m):
    """stationary_distribution finds pi @ P == pi on an asymmetric 3-state chain"""
    P = np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.4, 0.3],
        [0.2, 0.3, 0.5],
    ])
    pi = m.stationary_distribution(P)
    assert pi.shape == (3,), f"expected shape (3,), got {pi.shape}"
    assert np.all(pi >= 0) and abs(np.sum(pi) - 1.0) < 1e-9, f"pi must be a valid distribution, got {pi}"
    err = np.max(np.abs(pi @ P - pi))
    assert err < 1e-8, f"pi @ P != pi, max error {err:.2e}"
    # Closed form check: pi = [15/33, 9/33, 9/33] = [5/11, 3/11, 3/11]? Let's solve exact:
    A = np.vstack([P.T - np.eye(3), np.ones(3)])
    exact, *_ = np.linalg.lstsq(A, np.array([0.0, 0.0, 0.0, 1.0]), rcond=None)
    assert np.allclose(pi, exact, atol=1e-7), f"got {pi}, expected {exact}"


def test_stationary_two_state_exact(m):
    """stationary_distribution matches exact formula [b/(a+b), a/(a+b)] for 2-state chain"""
    a, b = 0.2, 0.6
    P = np.array([[1.0 - a, a], [b, 1.0 - b]])
    pi = m.stationary_distribution(P)
    want = np.array([b / (a + b), a / (a + b)])
    assert np.allclose(pi, want, atol=1e-8), f"got {pi}, expected {want}"


def test_total_variation_properties(m):
    """total_variation satisfies bounds, symmetry, and exact value on discrete distributions"""
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.1, 0.3, 0.6])
    d = m.total_variation(p, q)
    assert abs(d - 0.4) < 1e-12, f"expected 0.4, got {d}"
    assert abs(m.total_variation(q, p) - d) < 1e-12, "total_variation must be symmetric"
    assert abs(m.total_variation(p, p)) < 1e-12, "TV(p, p) must be 0"
    assert abs(m.total_variation(np.array([1.0, 0.0]), np.array([0.0, 1.0])) - 1.0) < 1e-12, "disjoint distributions have TV = 1"


def test_spectral_gap_known_chains(m):
    """spectral_gap equals 1 - |lambda_2| on 2-state and bottleneck chains"""
    # 2-state symmetric with switch prob p: eigenvalues 1 and 1 - 2p -> gap = 2p
    for p in (0.05, 0.3):
        P = np.array([[1.0 - p, p], [p, 1.0 - p]])
        g = m.spectral_gap(P)
        assert abs(g - 2.0 * p) < 1e-10, f"for p={p}, expected gap {2*p}, got {g}"
    # Negative second eigenvalue: [[0.1, 0.9], [0.9, 0.1]] has lambda_2 = -0.8 -> gap = 0.2
    P_neg = np.array([[0.1, 0.9], [0.9, 0.1]])
    g_neg = m.spectral_gap(P_neg)
    assert abs(g_neg - 0.2) < 1e-10, f"use |lambda_2| (modulus), expected 0.2, got {g_neg}"


def test_expected_hitting_times_gambler(m):
    """expected_hitting_times matches closed-form symmetric random walk on {0, 1, 2, 3, 4}"""
    # Symmetric random walk with absorbing endpoints 0 and 4: h[i] = i * (4 - i)
    P = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    h = m.expected_hitting_times(P, [0, 4])
    want = np.array([0.0, 3.0, 4.0, 3.0, 0.0])
    assert h.shape == (5,), f"expected shape (5,), got {h.shape}"
    assert np.allclose(h, want, atol=1e-9), f"got {h}, expected {want}"


def test_expected_hitting_times_single_target(m):
    """expected_hitting_times handles a single target state in an ergodic chain"""
    # Geometric waiting time: state 0 transitions to state 1 with prob 0.25 -> h[0] = 4.0
    P = np.array([[0.75, 0.25], [0.5, 0.5]])
    h = m.expected_hitting_times(P, [1])
    assert abs(h[1]) < 1e-12 and abs(h[0] - 4.0) < 1e-9, f"expected [4.0, 0.0], got {h}"
