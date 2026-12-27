import math
import numpy as np
from stat_lab.math_utils import t_ppf


def test_cluster_bootstrap_preserves_correlation(m):
    """cluster_bootstrap_ci resamples whole clusters, giving honest SE on correlated user data"""
    rng = np.random.default_rng(42)
    n_clusters, per_cluster = 30, 10
    user_effects = rng.normal(0.0, 1.5, size=n_clusters)
    vals = np.repeat(user_effects, per_cluster) + rng.normal(0.0, 0.3, size=n_clusters * per_cluster)
    cids = np.repeat(np.arange(n_clusters), per_cluster)
    lo, hi = m.cluster_bootstrap_ci(vals, cids, n_boot=600, alpha=0.05, seed=0)
    width = hi - lo
    cluster_means = vals.reshape(n_clusters, per_cluster).mean(axis=1)
    expected_width = 2.0 * 1.96 * float(np.std(cluster_means, ddof=1)) / math.sqrt(n_clusters)
    assert width > 0.75 * expected_width, (
        f"CI width {width:.3f} is far narrower than cluster-level width {expected_width:.3f}. "
        "Are you resampling individual rows instead of whole clusters?"
    )


def test_cluster_bootstrap_coverage(m):
    """cluster_bootstrap_ci achieves ~93-95% empirical coverage on correlated clustered data"""
    rng = np.random.default_rng(7)
    n_clusters, per_cluster = 30, 10
    cids = np.repeat(np.arange(n_clusters), per_cluster)
    covered = 0
    trials = 120
    for t in range(trials):
        u = rng.normal(0.0, 1.0, size=n_clusters)
        vals = np.repeat(u, per_cluster) + rng.normal(0.0, 1.0, size=n_clusters * per_cluster)
        lo, hi = m.cluster_bootstrap_ci(vals, cids, n_boot=250, alpha=0.05, seed=t)
        covered += int(lo <= 0.0 <= hi)
    cov = covered / trials
    assert cov >= 0.87, f"cluster bootstrap covered only {100*cov:.1f}% (expected ~94%)"


def test_bootstrap_mean_se_with_replacement(m):
    """bootstrap_mean_se resamples WITH replacement and matches analytic SE"""
    rng = np.random.default_rng(3)
    x = rng.normal(10.0, 3.0, size=50)
    se = m.bootstrap_mean_se(x, n_boot=1000, seed=1)
    want = float(np.std(x, ddof=0) / math.sqrt(len(x)))
    assert se > 0.05, f"bootstrap_mean_se returned {se:.6f} (~0). Check replace=True!"
    assert abs(se - want) / want < 0.12, f"got SE={se:.4f}, expected ~{want:.4f}"


def test_small_sample_ci_student_t(m):
    """small_sample_ci uses ddof=1 and Student-t critical value for any alpha"""
    x = np.array([1.2, 2.5, 1.8, 3.1, 2.0, 0.9, 2.7, 1.6], dtype=np.float64)
    n = len(x)
    mean = float(np.mean(x))
    se = float(np.std(x, ddof=1) / math.sqrt(n))
    for alpha in (0.05, 0.01):
        lo, hi = m.small_sample_ci(x, alpha=alpha)
        half = t_ppf(1.0 - alpha / 2.0, n - 1) * se
        assert abs(lo - (mean - half)) < 1e-9 and abs(hi - (mean + half)) < 1e-9, (
            f"alpha={alpha}: got ({lo:.4f}, {hi:.4f}), expected ({mean - half:.4f}, {mean + half:.4f}). "
            "Use ddof=1 and t_ppf(1 - alpha/2, n - 1)."
        )
