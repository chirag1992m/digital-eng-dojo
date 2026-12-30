import numpy as np


def test_predict_exact(m):
    """kalman_predict propagates mean and covariance analytically"""
    x = np.array([2.0, 1.5])
    P = np.array([[1.0, 0.2], [0.2, 0.5]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.array([[0.1, 0.0], [0.0, 0.2]])
    xp, Pp = m.kalman_predict(x, P, F, Q)
    assert np.allclose(xp, np.array([3.5, 1.5])), f"got xp={xp}"
    want_P = np.array([[2.0, 0.7], [0.7, 0.7]])
    assert np.allclose(Pp, want_P), f"got Pp={Pp}, expected {want_P}"


def test_update_scalar_and_joseph_psd(m):
    """kalman_update matches scalar Bayes rule and keeps covariance symmetric PSD"""
    # 1D precision-weighted average: prior N(0, 4), obs z=3 with R=1 -> mean = 3*4/5 = 2.4, var = 4/5 = 0.8
    xu, Pu = m.kalman_update(np.array([0.0]), np.array([[4.0]]), np.array([3.0]), np.array([[1.0]]), np.array([[1.0]]))
    assert np.allclose(xu, [2.4], atol=1e-10), f"expected [2.4], got {xu}"
    assert np.allclose(Pu, [[0.8]], atol=1e-10), f"expected [[0.8]], got {Pu}"

    # Ill-conditioned 2D update: Joseph form stays strictly symmetric & PSD
    P_ill = np.array([[1e6, 1e3], [1e3, 1.0 + 1e-6]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1e-4]])
    _, Pu2 = m.kalman_update(np.array([0.0, 0.0]), P_ill, np.array([1.0]), H, R)
    assert np.allclose(Pu2, Pu2.T, atol=1e-12), "updated covariance must be symmetric"
    eigs = np.linalg.eigvalsh(Pu2)
    assert np.all(eigs >= -1e-12), f"updated covariance must be PSD, got eigenvalues {eigs}"


def test_update_missing_observation(m):
    """kalman_update coasts cleanly when z is None or NaN"""
    xp = np.array([5.0, -1.0])
    Pp = np.array([[2.0, 0.3], [0.3, 1.0]])
    H, R = np.array([[1.0, 0.0]]), np.array([[4.0]])
    for missing in (None, np.array([np.nan])):
        xu, Pu = m.kalman_update(xp, Pp, missing, H, R)
        assert np.allclose(xu, xp) and np.allclose(Pu, Pp), "missing measurement should leave prediction unchanged"


def test_rts_smoother_beats_filter_and_matches_endpoint(m):
    """kalman_filter_and_smooth agrees at T-1 and strictly shrinks variance at earlier steps"""
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[0.05, 0.05], [0.05, 0.10]])
    R = np.array([[4.0]])
    x0 = np.array([0.0, 1.0])
    P0 = np.eye(2) * 5.0

    rng = np.random.default_rng(11)
    T = 40
    true_x = np.zeros((T, 2))
    true_x[0] = [0.0, 1.0]
    zs = np.zeros((T, 1))
    for t in range(T):
        if t > 0:
            true_x[t] = F @ true_x[t - 1] + rng.multivariate_normal(np.zeros(2), Q)
        zs[t] = H @ true_x[t] + rng.normal(0.0, 2.0, size=1)
    zs[15:25] = np.nan  # blackout

    xf, Pf, xs, Ps = m.kalman_filter_and_smooth(zs, F, H, Q, R, x0, P0)
    assert xf.shape == xs.shape == (T, 2)
    assert Pf.shape == Ps.shape == (T, 2, 2)
    # At final step T-1, smoother equals filter exactly
    assert np.allclose(xs[-1], xf[-1], atol=1e-10), "at t = T-1, x_smooth must equal x_filt"
    assert np.allclose(Ps[-1], Pf[-1], atol=1e-10), "at t = T-1, P_smooth must equal P_filt"
    # Smoother variance <= filter variance everywhere (and strictly smaller inside blackout)
    assert np.all(Ps[:, 0, 0] <= Pf[:, 0, 0] + 1e-9), "smoother variance must never exceed filter variance"
    assert Ps[20, 0, 0] < 0.6 * Pf[20, 0, 0], "inside blackout, RTS smoother should sharply reduce position variance"
