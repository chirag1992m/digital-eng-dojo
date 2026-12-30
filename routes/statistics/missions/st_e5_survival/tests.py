import numpy as np
from stat_lab.datasets import make_survival_cohort


def test_kaplan_meier_hand_example(m):
    """kaplan_meier matches exact hand-calculated survival and Greenwood SE with censoring"""
    times = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    events = np.array([1, 1, 0, 1, 0, 1])
    t, s, se = m.kaplan_meier(times, events)
    assert np.allclose(t, [1.0, 2.0, 3.0, 5.0]), f"unexpected event times: {t}"
    # t=1: n=6, d=1 -> S=5/6; t=2: n=5, d=1 -> S=(5/6)*(4/5)=2/3
    # t=3: n=3, d=1 -> S=(2/3)*(2/3)=4/9; t=5: n=1, d=1 -> S=0
    want_s = np.array([5.0 / 6.0, 2.0 / 3.0, 4.0 / 9.0, 0.0])
    assert np.allclose(s, want_s, atol=1e-10), f"survival curve mismatch: {s} vs {want_s}"
    gw1 = 1.0 / (6.0 * 5.0)
    gw2 = gw1 + 1.0 / (5.0 * 4.0)
    gw3 = gw2 + 1.0 / (3.0 * 2.0)
    want_se = np.array([want_s[0] * np.sqrt(gw1), want_s[1] * np.sqrt(gw2), want_s[2] * np.sqrt(gw3), 0.0])
    assert np.allclose(se, want_se, atol=1e-10), f"Greenwood SE mismatch: {se} vs {want_se}"


def test_log_rank_test_separation(m):
    """log_rank_test detects strong survival separation and stays quiet under identical arms"""
    t, e, arm = make_survival_cohort(n=500, hazard_ratio=0.5, seed=0)
    chi2, p = m.log_rank_test(t, e, arm)
    assert chi2 > 10.0 and p < 0.002, f"expected strong log-rank rejection at HR=0.5, got chi2={chi2:.2f}, p={p:.4f}"

    t0 = np.repeat(np.arange(1.0, 21.0), 2)
    e0 = np.ones(len(t0), dtype=np.int64)
    arm0 = np.tile([0, 1], 20)
    chi2_0, p0 = m.log_rank_test(t0, e0, arm0)
    assert abs(chi2_0) < 1e-10 and abs(p0 - 1.0) < 1e-8, f"identical arms should give chi2=0, p=1, got chi2={chi2_0:.4f}, p={p0:.4f}"


def test_cox_ph_fit_single_and_multi(m):
    """cox_ph_fit recovers proportional hazard ratios in single and multivariate cohorts"""
    t, e, arm = make_survival_cohort(n=1000, hazard_ratio=0.55, seed=2)
    beta, hr = m.cox_ph_fit(t, e, arm[:, None])
    assert beta.shape == (1,) and hr.shape == (1,)
    assert np.allclose(hr, np.exp(beta), atol=1e-10)
    assert abs(hr[0] - 0.55) < 0.16, f"expected HR near 0.55, got {hr[0]:.3f}"

    # Multivariate Cox check
    rng = np.random.default_rng(3)
    n = 800
    X = rng.normal(0.0, 1.0, size=(n, 2))
    true_b = np.array([0.7, -0.5])
    ev_t = rng.exponential(1.0 / (0.1 * np.exp(X @ true_b)))
    c_t = rng.uniform(4.0, 20.0, size=n)
    b_hat, hr_hat = m.cox_ph_fit(np.minimum(ev_t, c_t), (ev_t <= c_t).astype(np.int64), X)
    assert np.allclose(b_hat, true_b, atol=0.18), f"multivariate Cox beta {b_hat} too far from {true_b}"
    assert np.allclose(hr_hat, np.exp(b_hat), atol=1e-10)
