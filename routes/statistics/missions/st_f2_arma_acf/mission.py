META = dict(
    act=6, n=2, year=1970, title="Memory in time: ACF, PACF & AR(p)",
    tag="ACF, Yule-Walker PACF & stationarity",
    minutes=20, concepts=["arma_acf"],
    models="demand forecasting, econometrics, signal processing, and anomaly baselines",
    brief="""
Time-series points are not i.i.d.: yesterday's value echoes into today and tomorrow. Box and Jenkins showed how two complementary diagnostics identify the memory structure of a stationary series:
- **ACF** (`r_k`): total correlation between `x_t` and `x_{t−k}` (including indirect paths through intermediate lags). For an AR(p) process, ACF decays geometrically or oscillates slowly.
- **PACF** (`φ_{k,k}`): the *direct* correlation at lag `k` after controlling for lags `1 … k−1`. For an AR(p) process, PACF cuts off sharply to zero after lag `p`!

Equally vital is **stationarity**. In 1974, Granger and Newbold showed that regressing two *completely independent* random walks on each other routinely yields high `R²` and bogus `|t| > 2` — a trap known as **spurious regression** that vanishes as soon as you first-difference.

Implement four time-series primitives in pure NumPy:
- `acf(x, max_lag)` — biased sample autocorrelation `γ(k) / γ(0)` for lags `0 … max_lag` (biased scaling keeps the Toeplitz matrix positive semi-definite).
- `pacf_yule_walker(x, max_lag)` — exact partial autocorrelations via solving the `k × k` Yule–Walker Toeplitz system for each `k = 1 … max_lag`.
- `fit_ar(x, p)` — fit an AR(p) model `x_t = c + φ₁ x_{t−1} + … + φ_p x_{t−p} + ε_t` via Yule–Walker or OLS, returning `(coeffs, intercept, sigma2)`.
- `forecast_ar(x, coeffs, intercept, steps)` — recursive multi-step forecast for `steps` future timestamps.
""",
    refs=[],
    reads=[
        dict(t="Hyndman & Athanasopoulos — Forecasting: Principles and Practice (FPP3)", u="https://otexts.com/fpp3/"),
        dict(t="Box, Jenkins, Reinsel & Ljung — Time Series Analysis: Forecasting and Control", u="https://www.wiley.com/en-us/Time+Series+Analysis%3A+Forecasting+and+Control%2C+5th+Edition-p-9781118675021"),
        dict(t="Granger & Newbold (1974) — Spurious Regressions in Econometrics", u="https://doi.org/10.1016/0304-4076(74)90034-7"),
    ],
    hints=[
        "In `acf(x, max_lag)`, center `xc = x - np.mean(x)`, set `denom = np.dot(xc, xc)`, and for each `k >= 1` compute `np.dot(xc[:-k], xc[k:]) / denom` (same denominator for every lag!).",
        "In `pacf_yule_walker(x, max_lag)`, build the `k × k` Toeplitz matrix `R[i, j] = r[abs(i - j)]` from `r = acf(x, max_lag)`, solve `phi = np.linalg.solve(R, r[1:k+1])`, and take `phi[-1]`.",
        "In `forecast_ar(x, coeffs, intercept, steps)`, keep a rolling history buffer initialized with `list(x[-p:])`; at each step append `intercept + np.dot(coeffs, buf[-1:-p-1:-1])` (lag 1 multiplies `coeffs[0]`).",
    ],
    predict=[
        dict(id="pacf_lag2", q="We simulate a stationary AR(2) process with `φ₁ = 1.1, φ₂ = −0.55`. What is the measured **PACF at lag 2**?", lo=-0.95, hi=0.95, step=0.05, start=0.0, tol=0.25, unit=""),
        dict(id="spurious_pct", q="Across 200 pairs of *completely independent* random walks (`T = 250`), what **percentage** falsely reject `H₀: slope = 0` at `|t| > 2` (nominal 5%) when regressed in raw levels?", lo=0, hi=100, step=1, start=10, tol=22, unit="%"),
    ],
    knobs=[dict(id="ar_order", label="Fitted AR order p", options=[1, 2, 5], default=2)],
    goal="AR(p) beats naive persistence RMSE on held-out AR(2) forecasts, and first-differencing knocks the spurious false-positive rate down near 5%.",
    debrief="""
**1. ACF rings on; PACF cuts off.** Because `φ₁ = 1.1, φ₂ = −0.55` produces damped oscillations, the ACF stays large well past lag 2 (changing sign as it decays). The PACF strips out indirect paths and reveals the true order `p = 2` immediately: two sharp spikes (`+0.71, −0.55`), then noise inside the `±1.96 / √N` band.

**2. Picking the right `p` matters for multi-step forecasting.** Compare `ar_order = 1`, `2`, and `5`: AR(1) misses the negative lag-2 feedback and underperforms; AR(2) captures the oscillation and beats naive persistence across all horizons; AR(5) adds 3 noise parameters with no extra gain.

**3. Non-stationary levels fabricate correlations.** Independent random walks drift monotonically for long stretches, so OLS on levels flags ~75–80% of unrelated pairs as "statistically significant" (`|t| > 2`) with huge `R²`. First-differencing restores stationary i.i.d. increments and immediately brings the false-positive rate back to the nominal ~5%.

**On real data.** Monthly changes in CO2 at Mauna Loa have autocorrelation **0.92** at lag 12: plants breathe on a yearly schedule. AR(2) misses the seasons entirely, and AR(24) reproduces them. Yet over ten years both fall about **6 ppm** short (6.5 against 6.0), because emissions kept growing and a stationary model assumes the average change stays put. Matching the wiggles is not the same as predicting the level.
""",
)
