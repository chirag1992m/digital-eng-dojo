import math
import numpy as np


def test_bootstrap_samples_se(m):
    """bootstrap_samples resamples with replacement of size n and matches analytic SE of the mean"""
    rng = np.random.default_rng(10)
    x = rng.normal(5.0, 2.0, size=60)
    boots = m.bootstrap_samples(x, np.mean, n_boot=2000, seed=1)
    assert boots.shape == (2000,), f"expected shape (2000,), got {boots.shape}"
    emp_se = float(np.std(boots, ddof=1))
    want_se = float(np.std(x, ddof=0) / math.sqrt(len(x)))
    assert abs(emp_se - want_se) / want_se < 0.08, f"bootstrap SE {emp_se:.4f} differs from analytic {want_se:.4f}"
    boots_again = m.bootstrap_samples(x, np.mean, n_boot=200, seed=7)
    assert np.allclose(boots_again, m.bootstrap_samples(x, np.mean, n_boot=200, seed=7)), "seed must be deterministic"


def test_percentile_and_basic_ci(m):
    """percentile_ci and basic_ci reflect quantiles oppositely on skewed bootstrap draws"""
    boot = np.exp(np.linspace(-1.0, 2.0, 500))
    theta_hat = float(np.median(boot))
    p_lo, p_hi = m.percentile_ci(boot, alpha=0.10)
    b_lo, b_hi = m.basic_ci(theta_hat, boot, alpha=0.10)
    q05, q95 = np.quantile(boot, [0.05, 0.95])
    assert abs(p_lo - q05) < 1e-10 and abs(p_hi - q95) < 1e-10
    assert abs(b_lo - (2 * theta_hat - q95)) < 1e-10 and abs(b_hi - (2 * theta_hat - q05)) < 1e-10
    assert (p_hi - theta_hat) > (theta_hat - p_lo), "right-skewed percentile CI stretches right"
    assert (theta_hat - b_lo) > (b_hi - theta_hat), "basic CI flips the skew"


def test_studentized_ci(m):
    """studentized_ci brackets the sample mean and widens on skewed small samples"""
    rng = np.random.default_rng(3)
    x = rng.lognormal(0.0, 1.0, size=20)
    mean_x = float(np.mean(x))
    lo, hi = m.studentized_ci(x, np.mean, n_boot=300, n_inner=30, alpha=0.05, seed=0)
    assert lo < mean_x < hi, f"CI ({lo:.3f}, {hi:.3f}) should bracket sample mean {mean_x:.3f}"
    # Compare with normal CI: on right-skewed lognormal, bootstrap-t upper tail reaches further right
    boots = m.bootstrap_samples(x, np.mean, n_boot=400, seed=0)
    p_lo, p_hi = m.percentile_ci(boots, alpha=0.05)
    assert (hi - lo) > (p_hi - p_lo) * 0.95, "studentized CI should account for small-sample SE variability"


def test_jackknife_exact_variance_unbiasing(m):
    """jackknife_bias_se removes the exact 1/n bias of sample variance and matches mean SE"""
    rng = np.random.default_rng(99)
    x = rng.normal(3.0, 4.0, size=25)
    jk_var = m.jackknife_bias_se(x, lambda a: float(np.var(a, ddof=0)))
    unbiased_var = float(np.var(x, ddof=1))
    assert abs(jk_var["corrected"] - unbiased_var) < 1e-10, (
        f"jackknife-corrected 1/n variance {jk_var['corrected']:.6f} must equal ddof=1 variance {unbiased_var:.6f}"
    )
    jk_mean = m.jackknife_bias_se(x, np.mean)
    want_se = float(np.std(x, ddof=1) / math.sqrt(len(x)))
    assert abs(jk_mean["bias"]) < 1e-12, f"sample mean is unbiased, got jackknife bias {jk_mean['bias']}"
    assert abs(jk_mean["se"] - want_se) < 1e-11, f"jackknife mean SE {jk_mean['se']:.6f} != {want_se:.6f}"
