import numpy as np


def test_cusum_upward_and_downward(m):
    """cusum_detect tracks exact Page recurrence and catches both positive and negative shifts"""
    x = np.array([0.0, 2.0, 2.0, 2.0, 0.0])
    alarms, sp, sn = m.cusum_detect(x, mu0=0.0, k=0.5, h=3.0)
    # S_pos: [0.0, 1.5, 3.0, 4.5, 4.0] -> alarm at t=3 (4.5 > 3.0) and t=4 (4.0 > 3.0)
    assert np.allclose(sp, [0.0, 1.5, 3.0, 4.5, 4.0], atol=1e-12), f"got S_pos={sp}"
    assert np.allclose(sn, [0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12), f"got S_neg={sn}"
    assert list(alarms) == [3, 4], f"expected alarms [3, 4], got {alarms}"

    # Downward shift
    x_down = np.array([0.0, -2.5, -2.5, -2.5])
    alarms_d, sp_d, sn_d = m.cusum_detect(x_down, mu0=0.0, k=0.5, h=3.5)
    assert np.allclose(sn_d, [0.0, 2.0, 4.0, 6.0], atol=1e-12), f"got S_neg={sn_d}"
    assert list(alarms_d) == [2, 3], f"expected alarms [2, 3], got {alarms_d}"


def test_bocpd_valid_distribution(m):
    """bocpd returns normalized lower-triangular run-length posteriors and matching expected run length"""
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=50)
    R, erl, cp = m.bocpd(x, hazard=0.02, mu0=0.0, kappa0=0.5, alpha0=2.0, beta0=2.0)
    assert R.shape == (50, 50), f"expected shape (50, 50), got {R.shape}"
    assert erl.shape == (50,) and cp.shape == (50,)
    assert np.all(R >= 0.0), "probabilities must be non-negative"
    assert np.allclose(np.sum(R, axis=1), 1.0, atol=1e-9), "every row of R_mat must sum to 1"
    # Upper triangle (r > t) must be zero
    assert np.allclose(np.triu(R, k=1), 0.0), "run length r_t cannot exceed t"
    # expected_rl matches sum_r r * R[t, r] and cp_prob matches R[:, 0]
    want_erl = R @ np.arange(50, dtype=np.float64)
    assert np.allclose(erl, want_erl, atol=1e-9), "expected_rl must equal sum_r r * R_mat[t, r]"
    assert np.allclose(cp, R[:, 0], atol=1e-12), "cp_prob must equal R_mat[:, 0]"


def test_bocpd_detects_sharp_shift(m):
    """bocpd collapses expected run length sharply right after a strong regime shift"""
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(0.0, 1.0, size=60), rng.normal(4.0, 1.0, size=40)])
    R, erl, cp = m.bocpd(x, hazard=1.0 / 60.0, mu0=0.0, kappa0=0.25, alpha0=2.0, beta0=2.0)
    # Before shift, expected run length builds close to 59
    assert erl[58] > 45.0, f"expected run length before shift to exceed 45, got {erl[58]:.1f}"
    # At/right after shift, changepoint probability spikes and expected run length resets
    assert cp[60] > 0.35 or erl[62] < 6.0, f"missed strong +4σ shift: cp[60]={cp[60]:.3f}, erl[62]={erl[62]:.1f}"
    assert erl[65] < 10.0, f"5 steps after +4σ shift, expected run length should be near 5, got {erl[65]:.1f}"
    # Then grows again in the new regime
    assert 20.0 < erl[90] < 38.0, f"30 steps into new regime, expected_rl should be ~30, got {erl[90]:.1f}"
