import numpy as np


def _sim_ar(coeffs, intercept, sigma, n, seed=0):
    rng = np.random.default_rng(seed)
    p = len(coeffs)
    burn = 200
    x = np.zeros(n + burn, dtype=np.float64)
    eps = rng.normal(0.0, sigma, size=n + burn)
    for t in range(p, n + burn):
        x[t] = intercept + sum(coeffs[k] * x[t - 1 - k] for k in range(p)) + eps[t]
    return x[burn:]


def test_acf_psd_and_ar1(m):
    """acf returns 1 at lag 0, biased PSD Toeplitz, and matches phi^k on AR(1)"""
    x = _sim_ar([0.8], 0.0, 1.0, 4000, seed=1)
    r = m.acf(x, 5)
    assert r.shape == (6,), f"expected length 6, got {r.shape}"
    assert abs(r[0] - 1.0) < 1e-12, f"acf[0] must be 1.0, got {r[0]}"
    for k in range(1, 5):
        assert abs(r[k] - 0.8 ** k) < 0.08, f"lag {k}: got {r[k]:.3f}, expected ~{0.8**k:.3f}"
    # Biased ACF guarantees PSD Toeplitz even on tiny series
    tiny = np.array([1.0, -2.0, 3.0, -1.0, 2.0])
    rt = m.acf(tiny, 4)
    idx = np.arange(5)
    R = rt[np.abs(idx[:, None] - idx[None, :])]
    eigmin = float(np.min(np.linalg.eigvalsh(R)))
    assert eigmin >= -1e-10, f"Toeplitz matrix is not PSD (min eig {eigmin:.3e}); use biased denominator sum(xc^2)"


def test_pacf_ar2_cutoff(m):
    """pacf_yule_walker recovers lag 1 & 2 spikes and cuts off after lag 2 on AR(2)"""
    x = _sim_ar([1.1, -0.55], 0.5, 1.0, 5000, seed=2)
    p = m.pacf_yule_walker(x, 6)
    assert p.shape == (7,), f"expected length 7, got {p.shape}"
    assert abs(p[0] - 1.0) < 1e-12, f"pacf[0] must be 1.0, got {p[0]}"
    assert abs(p[1] - (1.1 / 1.55)) < 0.07, f"pacf[1] got {p[1]:.3f}, expected ~0.710"
    assert abs(p[2] - (-0.55)) < 0.07, f"pacf[2] got {p[2]:.3f}, expected ~-0.550"
    assert np.all(np.abs(p[3:]) < 0.07), f"PACF should cut off after lag 2, got lags 3..6 = {p[3:]}"


def test_fit_ar_recovers_parameters(m):
    """fit_ar recovers AR(2) coefficients, intercept, and innovation variance"""
    x = _sim_ar([0.9, -0.4], 2.0, 1.2, 4000, seed=3)
    coeffs, intercept, sigma2 = m.fit_ar(x, 2)
    assert coeffs.shape == (2,), f"expected shape (2,), got {coeffs.shape}"
    assert abs(coeffs[0] - 0.9) < 0.08 and abs(coeffs[1] - (-0.4)) < 0.08, f"got coeffs {coeffs}"
    assert abs(intercept - 2.0) < 0.35, f"got intercept {intercept:.3f}, expected ~2.0"
    assert abs(sigma2 - 1.44) < 0.15, f"got sigma2 {sigma2:.3f}, expected ~1.44"


def test_forecast_ar_exact_recursion(m):
    """forecast_ar computes exact multi-step recursion"""
    hist = np.array([1.0, 2.0, 4.0])
    coeffs = np.array([0.5, -0.25])
    c = 1.0
    got = m.forecast_ar(hist, coeffs, c, 3)
    # y_1 = 1 + 0.5*4 - 0.25*2 = 2.5
    # y_2 = 1 + 0.5*2.5 - 0.25*4 = 1.25
    # y_3 = 1 + 0.5*1.25 - 0.25*2.5 = 1.0
    want = np.array([2.5, 1.25, 1.0])
    assert got.shape == (3,), f"expected shape (3,), got {got.shape}"
    assert np.allclose(got, want, atol=1e-10), f"got {got}, expected {want}"
