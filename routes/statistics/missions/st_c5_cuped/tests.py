import numpy as np
from stat_lab.datasets import make_ab_with_pre_metric
from stat_lab.math_utils import t_two_sided_p


def test_cuped_theta_and_zero_var(m):
    """cuped_theta matches Cov(Y, X) / Var(X) and returns 0 for constant covariates"""
    rng = np.random.default_rng(0)
    x = rng.normal(10.0, 4.0, size=500)
    y = 3.0 + 2.5 * x + rng.normal(0.0, 0.5, size=500)
    th = m.cuped_theta(y, x)
    want = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    assert abs(th - want) < 1e-8, f"expected theta={want:.6f}, got {th:.6f}"
    assert m.cuped_theta(y, np.ones_like(x) * 7.0) == 0.0, "constant covariate must give theta=0.0"


def test_cuped_adjust_preserves_mean_and_reduces_variance(m):
    """cuped_adjust preserves sample mean and cuts variance by rho^2"""
    rng = np.random.default_rng(1)
    x = rng.normal(50.0, 10.0, size=2000)
    y = 20.0 + 0.8 * x + rng.normal(0.0, 6.0, size=2000)
    adj = m.cuped_adjust(y, x)
    assert abs(float(np.mean(adj)) - float(np.mean(y))) < 1e-9, "CUPED adjustment must preserve pooled mean"
    rho = float(np.corrcoef(y, x)[0, 1])
    var_red = 1.0 - float(np.var(adj, ddof=1) / np.var(y, ddof=1))
    assert abs(var_red - rho ** 2) < 1e-6, f"variance reduction {var_red:.5f} should equal rho^2={rho**2:.5f}"


def test_cuped_ab_pooled_and_shift_invariant(m):
    """cuped_ab_test pools theta/mean across arms, is shift-invariant in X, and shrinks SE by sqrt(1-rho^2)"""
    x, y, trt = make_ab_with_pre_metric(n_per_arm=2000, lift=0.50, rho=0.80, noise_sd=3.0, seed=4)
    yc, xc = y[trt == 0], x[trt == 0]
    yt, xt = y[trt == 1], x[trt == 1]
    lift, se_raw, se_cuped, vr, p_raw, p_cuped = m.cuped_ab_test(yc, xc, yt, xt)

    assert abs(vr - 0.64) < 0.05, f"expected variance reduction near rho^2=0.64, got {vr:.4f}"
    assert se_cuped < se_raw * 0.65, f"expected se_cuped ({se_cuped:.4f}) << se_raw ({se_raw:.4f})"
    assert p_cuped < 0.005, f"CUPED should strongly detect lift=0.50: p_cuped={p_cuped:.4f}"
    want_p_cup = float(t_two_sided_p(lift / se_cuped, 3998))
    assert abs(p_cuped - want_p_cup) < 1e-4, f"p_cuped={p_cuped:.6f} does not match Welch t p-value ~{want_p_cup:.6f}"
    raw_lift = float(np.mean(yt) - np.mean(yc))
    want_p_raw = float(t_two_sided_p(raw_lift / se_raw, 3998))
    assert abs(p_raw - want_p_raw) < 1e-4, f"p_raw={p_raw:.6f} does not match Welch t p-value ~{want_p_raw:.6f}"

    # Shifting X by a huge constant MUST NOT change lift or SE (catches uncentered arm-specific adjustment!)
    lift2, _, se2, vr2, _, _ = m.cuped_ab_test(yc, xc + 1000.0, yt, xt + 1000.0)
    assert abs(lift - lift2) < 1e-9, f"lift changed by {lift2 - lift:.4f} when shifting X by +1000"
    assert abs(se_cuped - se2) < 1e-9 and abs(vr - vr2) < 1e-9

    # Verify pooled theta matches pooled adjustment when arms have slightly different X means
    theta_pool = m.cuped_theta(y, x)
    want_lift = raw_lift - theta_pool * float(np.mean(xt) - np.mean(xc))
    assert abs(lift - want_lift) < 1e-8, f"lift={lift:.6f} does not match pooled CUPED formula {want_lift:.6f}"
