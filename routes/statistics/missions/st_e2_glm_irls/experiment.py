import numpy as np
from stat_lab.real import load_bike, load_heart
from stat_lab.math_utils import sigmoid


def _sample_counts(rng, mu, alpha):
    if alpha <= 0.0:
        return rng.poisson(mu).astype(np.float64)
    lam = rng.gamma(shape=1.0 / alpha, scale=alpha * mu)
    return rng.poisson(lam).astype(np.float64)


def run(m, lab, overdisp=0.5):
    lab.chart("counts", "Poisson IRLS vs naive OLS on count data",
              "predictor x", "predicted mean count", ref={"y": 0.0, "label": "Zero count"})
    lab.chart("conv", "Convergence: IRLS Newton steps vs first-order gradient descent",
              "iteration", "logistic deviance")
    lab.chart("se_cmp", f"Slope SE & 95% CI coverage under overdispersion alpha = {overdisp}",
              "method", "95% CI coverage (%)", kind="bar", ref={"y": 95.0, "label": "Nominal 95%"})

    # 1. Poisson IRLS vs naive OLS on count data
    lab.status("Fitting Poisson IRLS vs naive OLS on count data", 0.15)
    rng = np.random.default_rng(11)
    n = 500
    x = rng.uniform(-1.6, 2.0, size=n)
    X = np.column_stack([np.ones(n), x])
    true_beta = np.array([-0.3, 1.15])
    y = rng.poisson(np.exp(X @ true_beta)).astype(np.float64)

    beta_p, _, _ = m.irls_poisson(X, y)
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    ols_preds = X @ beta_ols
    pois_preds = np.exp(X @ beta_p)
    neg_ols = int(np.sum(ols_preds < 0.0))

    grid = np.linspace(-1.6, 2.0, 25)
    Xg = np.column_stack([np.ones_like(grid), grid])
    for xi, yt, yp, yo in zip(grid, np.exp(Xg @ true_beta), np.exp(Xg @ beta_p), Xg @ beta_ols):
        lab.point("counts", "True E[Y | x]", float(xi), float(yt))
        lab.point("counts", "Poisson IRLS", float(xi), float(yp))
        lab.point("counts", "Naive OLS", float(xi), float(yo))

    # 2. Convergence speed: IRLS vs Gradient Descent on logistic regression
    lab.status("Comparing IRLS vs gradient descent convergence", 0.45)
    n_log = 500
    Xl = np.column_stack([np.ones(n_log), rng.normal(size=(n_log, 2))])
    yl = (rng.random(n_log) < sigmoid(Xl @ np.array([-0.4, 1.5, -1.1]))).astype(np.float64)
    _, _, dev_opt = m.irls_logistic(Xl, yl, max_iter=25, tol=1e-11)

    irls_iters = 25
    for k in range(1, 13):
        _, _, dk = m.irls_logistic(Xl, yl, max_iter=k, tol=0.0)
        lab.point("conv", "IRLS (Newton)", k, dk)
        if irls_iters == 25 and abs(dk - dev_opt) < 1e-6:
            irls_iters = k

    # First-order gradient descent with well-tuned step size
    b_gd = np.zeros(3, dtype=np.float64)
    lr = 0.25 / n_log
    for k in range(1, 101):
        mu_gd = np.clip(sigmoid(Xl @ b_gd), 1e-12, 1.0 - 1e-12)
        b_gd = b_gd + lr * (Xl.T @ (yl - mu_gd))
        if k <= 12 or k % 4 == 0:
            mu_now = np.clip(sigmoid(Xl @ b_gd), 1e-12, 1.0 - 1e-12)
            d_gd = float(-2.0 * np.sum(yl * np.log(mu_now) + (1.0 - yl) * np.log(1.0 - mu_now)))
            lab.point("conv", "Gradient descent", k, d_gd)

    # 3. Overdispersion diagnostic on Negative Binomial counts
    lab.status(f"Running overdispersion simulation (alpha = {overdisp})", 0.70)
    n_nb, n_trials = 300, 260
    cov_naive, cov_quasi = 0, 0
    phis, naive_ses, quasi_ses, slopes = [], [], [], []
    true_nb = np.array([1.4, 0.6])
    for t in range(n_trials):
        rng_t = np.random.default_rng(500 + t)
        xt = rng_t.uniform(-0.5, 0.5, size=n_nb)
        Xt = np.column_stack([np.ones(n_nb), xt])
        yt = _sample_counts(rng_t, np.exp(Xt @ true_nb), overdisp)
        bt, st, _ = m.irls_poisson(Xt, yt)
        phi_t = m.dispersion_estimate(yt, np.exp(Xt @ bt), 2)
        se_q = st[1] * np.sqrt(max(phi_t, 1.0))
        phis.append(phi_t)
        naive_ses.append(st[1])
        quasi_ses.append(se_q)
        slopes.append(bt[1])
        if abs(bt[1] - true_nb[1]) <= 1.96 * st[1]:
            cov_naive += 1
        if abs(bt[1] - true_nb[1]) <= 1.96 * se_q:
            cov_quasi += 1

    mean_phi = float(np.mean(phis))
    cov_naive_pct = 100.0 * cov_naive / n_trials
    cov_quasi_pct = 100.0 * cov_quasi / n_trials
    emp_sd = float(np.std(slopes, ddof=1))

    lab.bar("se_cmp", "Naive Poisson SE", cov_naive_pct, "95% CI coverage")
    lab.bar("se_cmp", "Quasi-Poisson (SE * sqrt(phi))", cov_quasi_pct, "95% CI coverage")

    lab.metric("Poisson IRLS slope", round(float(beta_p[1]), 3), "", f"true = {true_beta[1]:.2f}, neg preds = {int(np.sum(pois_preds < 0))}")
    lab.metric("Naive OLS negative predictions", neg_ols, f"of {n} rows", f"min OLS pred = {np.min(ols_preds):.2f}")
    lab.metric("IRLS iterations to 1e-6", irls_iters, "steps", "vs 100+ for gradient descent")
    lab.metric("Pearson dispersion phi", round(mean_phi, 2), "", f"emp SD {emp_sd:.3f} vs naive SE {np.mean(naive_ses):.3f}")
    lab.metric("Overdispersed 95% CI coverage", round(cov_quasi_pct, 1), "% quasi", f"naive Poisson = {cov_naive_pct:.1f}%")

    _real_data(m, lab)
    lab.answer("irls_iters", irls_iters)
    lab.answer("dispersion", round(mean_phi, 2))
    ok = (abs(beta_p[1] - true_beta[1]) < 0.15) and (np.min(pois_preds) > 0.0) and (cov_quasi_pct >= 90.0)
    lab.goal(ok, f"Poisson slope {beta_p[1]:.3f} (true {true_beta[1]:.2f}), 0 negative predictions (OLS had {neg_ols}), quasi-Poisson coverage {cov_quasi_pct:.1f}%.")


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    B = load_bike()
    hour = np.eye(24)[B["hr"].astype(np.int64)]
    X = np.column_stack([hour, B["temp"] - 0.5, B["hum"] - 0.6, B["workingday"], B["yr"]])
    y = B["cnt"]
    beta, se, _ = m.irls_poisson(X, y)
    mu = np.exp(X @ beta)
    phi = m.dispersion_estimate(y, mu, X.shape[1])
    lab.chart("real_bike", "Real data: hourly bike rentals, spread around a Poisson regression", "predicted rentals per hour", "variance of actual rentals", logx=True, logy=True)
    order = np.argsort(mu)
    for g in np.array_split(order, 20):
        a = float(np.mean(mu[g]))
        lab.point("real_bike", "observed", a, float(np.mean((y[g] - mu[g]) ** 2)))
        lab.point("real_bike", "Poisson assumes", a, a)
    lab.metric("Bike rentals: dispersion", phi, "", f"Poisson assumes 1, so standard errors must grow {np.sqrt(phi):.1f}x")
    H = load_heart()
    Z = np.column_stack([H[k] for k in ("ejection_fraction", "serum_creatinine", "age")])
    b, s, _ = m.irls_logistic(np.column_stack([np.ones(len(Z)), (Z - Z.mean(axis=0)) / Z.std(axis=0)]), H["DEATH_EVENT"])
    lab.metric("Heart failure: odds ratio per SD of ejection fraction", float(np.exp(b[1])), "", f"95% CI {np.exp(b[1] - 1.96 * s[1]):.2f} to {np.exp(b[1] + 1.96 * s[1]):.2f}; an association, not a treatment effect")
