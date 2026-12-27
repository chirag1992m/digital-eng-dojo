import numpy as np


def test_mh_1d_normal(m):
    """Metropolis-Hastings recovers mean and std of a 1D Gaussian"""
    log_p = lambda x: -0.5 * float(((x[0] - 2.0) / 1.5) ** 2)
    samples, acc = m.metropolis_hastings(log_p, np.array([0.0]), step_size=1.8, n_steps=8000, burn_in=500, seed=0)
    assert samples.shape == (8000, 1), f"expected shape (8000, 1), got {samples.shape}"
    assert 0.2 < acc < 0.85, f"unexpected acceptance rate {acc:.3f}"
    mean = float(np.mean(samples))
    sd = float(np.std(samples))
    assert abs(mean - 2.0) < 0.15, f"sample mean {mean:.3f} too far from 2.0"
    assert abs(sd - 1.5) < 0.15, f"sample std {sd:.3f} too far from 1.5"


def test_mh_2d_correlated(m):
    """Metropolis-Hastings recovers mean and correlation of a 2D Gaussian"""
    mu = np.array([1.0, -2.0])
    cov = np.array([[1.0, 0.8], [0.8, 1.0]])
    prec = np.linalg.inv(cov)

    def log_p(x):
        d = x - mu
        return -0.5 * float(d @ prec @ d)

    samples, acc = m.metropolis_hastings(log_p, np.array([0.0, 0.0]), step_size=0.8, n_steps=6000, burn_in=800, seed=1)
    assert samples.shape == (6000, 2)
    est_mu = np.mean(samples, axis=0)
    est_cov = np.cov(samples.T)
    assert np.allclose(est_mu, mu, atol=0.15), f"posterior mean {est_mu} far from {mu}"
    assert abs(est_cov[0, 1] - 0.8) < 0.15, f"estimated covariance {est_cov[0, 1]:.3f} far from 0.8"


def test_ess_iid_vs_ar1(m):
    """ESS is near N for i.i.d. draws and drops sharply for sticky AR(1) chains"""
    rng = np.random.default_rng(7)
    n = 4000
    iid = rng.normal(0.0, 1.0, size=n)
    ess_iid = m.effective_sample_size(iid)
    assert 0.75 * n <= ess_iid <= n + 1e-6, f"i.i.d. ESS should be near {n}, got {ess_iid:.1f}"

    # Sticky AR(1) with phi = 0.95 => asymptotic tau = (1+0.95)/(1-0.95) = 39 => ESS ~ 102
    phi = 0.95
    ar = np.empty(n)
    ar[0] = rng.normal()
    noise = rng.normal(size=n)
    for t in range(1, n):
        ar[t] = phi * ar[t - 1] + np.sqrt(1.0 - phi * phi) * noise[t]
    ess_ar = m.effective_sample_size(ar)
    assert 40.0 < ess_ar < 220.0, f"AR(1) phi=0.95 ESS should be ~100, got {ess_ar:.1f}"
    assert ess_ar < ess_iid / 15.0


def test_split_rhat_converged_stuck_and_drifting(m):
    """split_rhat is ~1.0 when converged, and > 1.5 for both stuck modes and drifting chains"""
    rng = np.random.default_rng(11)
    # 4 converged i.i.d. chains
    good = rng.normal(0.0, 1.0, size=(4, 1000))
    r_good = m.split_rhat(good)
    assert 0.99 <= r_good < 1.02, f"converged chains should give split R-hat ~ 1.0, got {r_good:.4f}"

    # 4 chains stuck in separate modes
    stuck = rng.normal(0.0, 0.5, size=(4, 1000))
    stuck[:2] -= 3.0
    stuck[2:] += 3.0
    r_stuck = m.split_rhat(stuck)
    assert r_stuck > 3.0, f"chains stuck in separate modes should give R-hat >> 1, got {r_stuck:.3f}"

    # 4 chains all drifting together from -3 to +3 (unsplit R-hat misses this; split R-hat catches it!)
    trend = np.linspace(-3.0, 3.0, 1000)
    drift = trend[None, :] + rng.normal(0.0, 0.5, size=(4, 1000))
    r_drift = m.split_rhat(drift)
    assert r_drift > 1.6, f"non-stationary drifting chains must be caught by split R-hat, got {r_drift:.3f}"
