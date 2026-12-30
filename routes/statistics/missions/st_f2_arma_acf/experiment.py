import numpy as np
from stat_lab.real import load_monthly


def simulate_ar2(n=700, phi=(1.1, -0.55), intercept=1.0, sigma=1.0, seed=42):
    rng = np.random.default_rng(seed)
    burn = 200
    x = np.zeros(n + burn, dtype=np.float64)
    eps = rng.normal(0.0, sigma, size=n + burn)
    for t in range(2, n + burn):
        x[t] = intercept + phi[0] * x[t - 1] + phi[1] * x[t - 2] + eps[t]
    return x[burn:]


def ols_r2_and_t(x, y):
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    sxx = float(np.dot(xc, xc))
    syy = float(np.dot(yc, yc))
    if sxx <= 0.0 or syy <= 0.0:
        return 0.0, 0.0
    beta = float(np.dot(xc, yc)) / sxx
    resid = yc - beta * xc
    sse = float(np.dot(resid, resid))
    r2 = max(0.0, 1.0 - sse / syy)
    se = np.sqrt(max(sse / max(len(x) - 2, 1), 1e-18) / sxx)
    t_stat = abs(beta) / se
    return r2, float(t_stat)


def run(m, lab, ar_order=2):
    ar_order = int(ar_order)
    lab.status("Simulating AR(2) process and computing ACF / PACF", 0.2)
    x = simulate_ar2(n=700, phi=(1.1, -0.55), intercept=1.0, sigma=1.0, seed=42)
    train, test = x[:500], x[500:]

    max_lag = 10
    r_acf = m.acf(train, max_lag)
    r_pacf = m.pacf_yule_walker(train, max_lag)

    lab.chart("corr", "AR(2) diagnostic: ACF decays & oscillates, PACF cuts off after lag 2",
              "lag k", "correlation", kind="bar")
    for k in range(1, max_lag + 1):
        lab.bar("corr", f"lag {k}", float(r_acf[k]), "ACF")
        lab.bar("corr", f"lag {k}", float(r_pacf[k]), "PACF")

    lab.status(f"Fitting AR({ar_order}) and evaluating multi-step forecasts", 0.5)
    coeffs, intercept, sigma2 = m.fit_ar(train, ar_order)
    horizons = 10
    n_origins = len(test) - horizons
    ar_sq = np.zeros(horizons, dtype=np.float64)
    naive_sq = np.zeros(horizons, dtype=np.float64)
    for idx in range(n_origins):
        hist = x[: 500 + idx]
        truth = x[500 + idx : 500 + idx + horizons]
        preds = m.forecast_ar(hist, coeffs, intercept, horizons)
        ar_sq += (preds - truth) ** 2
        naive_sq += (hist[-1] - truth) ** 2
    ar_rmse = np.sqrt(ar_sq / n_origins)
    naive_rmse = np.sqrt(naive_sq / n_origins)

    lab.chart("fcast", f"Held-out multi-step forecast RMSE: AR({ar_order}) vs naive persistence",
              "forecast horizon h", "RMSE")
    for h in range(1, horizons + 1):
        lab.point("fcast", f"AR({ar_order})", h, float(ar_rmse[h - 1]))
        lab.point("fcast", "Naive persistence", h, float(naive_rmse[h - 1]))

    lab.status("Running Granger & Newbold spurious regression experiment", 0.8)
    rng = np.random.default_rng(7)
    n_pairs, T_rw = 200, 250
    r2_lvl, t_lvl, r2_diff, t_diff = [], [], [], []
    for _ in range(n_pairs):
        rw1 = np.cumsum(rng.normal(0.0, 1.0, size=T_rw))
        rw2 = np.cumsum(rng.normal(0.0, 1.0, size=T_rw))
        r2a, ta = ols_r2_and_t(rw1, rw2)
        r2b, tb = ols_r2_and_t(np.diff(rw1), np.diff(rw2))
        r2_lvl.append(r2a)
        t_lvl.append(ta)
        r2_diff.append(r2b)
        t_diff.append(tb)

    spurious_pct = float(100.0 * np.mean(np.array(t_lvl) > 2.0))
    diff_fp_pct = float(100.0 * np.mean(np.array(t_diff) > 2.0))
    mean_r2_lvl = float(np.mean(r2_lvl))
    mean_r2_diff = float(np.mean(r2_diff))

    lab.chart("spurious", "200 independent random-walk pairs: levels vs first differences",
              "metric", "value", kind="bar")
    lab.bar("spurious", "Mean R²", mean_r2_lvl, "Raw levels (non-stationary)")
    lab.bar("spurious", "Mean R²", mean_r2_diff, "First differences (stationary)")
    lab.bar("spurious", "False |t| > 2 rate", spurious_pct / 100.0, "Raw levels (non-stationary)")
    lab.bar("spurious", "False |t| > 2 rate", diff_fp_pct / 100.0, "First differences (stationary)")

    avg_ar_rmse = float(np.mean(ar_rmse))
    avg_naive_rmse = float(np.mean(naive_rmse))
    lab.metric("PACF lag 1 / lag 2", float(r_pacf[2]), "at lag 2", f"lag 1 = {r_pacf[1]:.3f}, lag 3 = {r_pacf[3]:.3f}")
    lab.metric(f"AR({ar_order}) mean RMSE", avg_ar_rmse, "across h=1..10", f"1-step = {ar_rmse[0]:.3f}, σ̂² = {sigma2:.2f}")
    lab.metric("Naive persistence RMSE", avg_naive_rmse, "across h=1..10", f"1-step = {naive_rmse[0]:.3f}")
    lab.metric("Spurious |t|>2 (levels)", spurious_pct, "%", f"mean R² = {mean_r2_lvl:.3f}")
    lab.metric("False |t|>2 (differenced)", diff_fp_pct, "%", f"mean R² = {mean_r2_diff:.4f}")

    _real_data(m, lab)
    lab.answer("pacf_lag2", float(r_pacf[2]))
    lab.answer("spurious_pct", spurious_pct)
    lab.goal(
        avg_ar_rmse < avg_naive_rmse and diff_fp_pct < 12.0,
        f"AR({ar_order}) RMSE = {avg_ar_rmse:.3f} vs naive {avg_naive_rmse:.3f}; differencing cuts spurious |t|>2 from {spurious_pct:.1f}% to {diff_fp_pct:.1f}%.",
    )


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    co2, _, _ = load_monthly()
    d = np.diff(co2)
    train, test = d[:-120], co2[-120:]
    r = m.acf(train, 36)
    lab.chart("real_acf", "Real data: autocorrelation of monthly CO2 changes at Mauna Loa, 1959-2014", "lag (months)", "autocorrelation")
    for k in range(37):
        lab.point("real_acf", "ACF", k, float(r[k]))
    lab.chart("real_co2", "Real data: ten-year CO2 forecast from data up to 2014", "year", "CO2 (ppm)")
    out = {}
    for p in (2, 13, 24):
        c, b, _ = m.fit_ar(train, p)
        path = co2[-121] + np.cumsum(m.forecast_ar(train, c, b, 120))
        out[p] = float(np.sqrt(np.mean((path - test) ** 2)))
        if p != 13:
            for k in range(0, 120, 3):
                lab.point("real_co2", f"AR({p}) forecast", 2015 + k / 12, float(path[k]))
    for k in range(0, 120, 3):
        lab.point("real_co2", "measured", 2015 + k / 12, float(test[k]))
    lab.metric("CO2: ten-year forecast error, AR(24)", out[24], "ppm RMSE", f"AR(2) {out[2]:.1f}, AR(13) {out[13]:.1f}; ACF at lag 12 is {r[12]:.2f}")
