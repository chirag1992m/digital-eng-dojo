import math
import numpy as np
from stat_lab.real import load_wine


def _make_target(mean, rho):
    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=np.float64)
    prec = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(prec)
    const = -math.log(2.0 * math.pi) + 0.5 * float(logdet)

    def log_p(z):
        d = z - mean
        return const - 0.5 * float(d @ prec @ d)

    def grad_log_p(z):
        return -(prec @ (z - mean))

    return cov, prec, log_p, grad_log_p


def run(m, lab, rho=0.9):
    target_mean = np.array([1.5, -1.0], dtype=np.float64)
    rhos = [0.0, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95]

    lab.chart("var_collapse", "Mean-field VI marginal variance vs correlation ρ (true variance = 1.0)",
              "target correlation ρ", "fitted marginal variance",
              ref={"y": 1.0, "label": "true marginal var"})
    lab.chart("elbo", f"ELBO convergence at ρ = {rho}", "optimization step", "ELBO (nats)",
              ref={"y": 0.5 * math.log(max(1.0 - rho * rho, 1e-9)), "label": "exact mean-field ceiling"})
    lab.chart("scatter", f"True posterior p(z) vs fitted mean-field q(z) at ρ = {rho}",
              "z₀", "z₁", kind="scatter")

    fitted = {}
    for idx, r in enumerate(rhos):
        lab.status(f"Fitting mean-field VI at correlation ρ = {r}", 0.1 + 0.11 * idx)
        cov, prec, lp, glp = _make_target(target_mean, r)
        mu_q, sd_q, hist = m.fit_mean_field_vi(lp, glp, d=2, steps=450, lr=0.08, n_mc=48, seed=20 + idx)
        exact_elbo = m.gaussian_elbo_exact(mu_q, np.log(sd_q), target_mean, prec)
        opt_elbo = 0.5 * math.log(max(1.0 - r * r, 1e-12))
        var_ratio = float(np.mean(sd_q * sd_q))
        mean_err = float(np.linalg.norm(mu_q - target_mean))
        fitted[r] = dict(mu_q=mu_q, sd_q=sd_q, hist=hist, exact_elbo=exact_elbo,
                         opt_elbo=opt_elbo, var_ratio=var_ratio, mean_err=mean_err, cov=cov)

        lab.point("var_collapse", "Fitted mean-field VI variance", r, var_ratio)
        lab.point("var_collapse", "Analytical theory (1 − ρ²)", r, 1.0 - r * r)

    # Plot ELBO trajectory for selected rho
    sel = fitted[rho]
    for t in range(0, len(sel["hist"]), 4):
        lab.point("elbo", f"MC ELBO (ρ = {rho})", t + 1, float(sel["hist"][t]))

    # Scatter of true posterior draws vs mean-field q draws at selected rho
    rng = np.random.default_rng(99)
    true_draws = rng.multivariate_normal(target_mean, sel["cov"], size=160)
    vi_draws = sel["mu_q"][None, :] + sel["sd_q"][None, :] * rng.normal(0.0, 1.0, size=(160, 2))
    for p in true_draws:
        lab.point("scatter", "True posterior p(z)", float(p[0]), float(p[1]))
    for p in vi_draws:
        lab.point("scatter", "Mean-field q(z)", float(p[0]), float(p[1]))

    ref9 = fitted[0.9]
    lab.metric(f"Fitted marginal var (ρ={rho})", sel["var_ratio"], "× true", f"theory 1 − ρ² = {1.0 - rho * rho:.3f}")
    lab.metric(f"Posterior mean error (ρ={rho})", sel["mean_err"], "", f"fitted ({sel['mu_q'][0]:.2f}, {sel['mu_q'][1]:.2f})")
    lab.metric(f"Final exact ELBO (ρ={rho})", sel["exact_elbo"], "nats", f"ceiling = {sel['opt_elbo']:.3f} nats")
    lab.metric("Variance collapse at ρ = 0.95", fitted[0.95]["var_ratio"], "× true", "more than 10× too narrow!")

    _real_data(m, lab)
    lab.answer("var_ratio", ref9["var_ratio"])
    lab.answer("mean_err", ref9["mean_err"])

    ok = (abs(sel["exact_elbo"] - sel["opt_elbo"]) < 0.06
          and sel["mean_err"] < 0.10
          and abs(sel["var_ratio"] - (1.0 - rho * rho)) < 0.06)
    lab.goal(ok,
             f"At ρ={rho}: ELBO {sel['exact_elbo']:.3f} (ceiling {sel['opt_elbo']:.3f}), mean error {sel['mean_err']:.3f}, var ratio {sel['var_ratio']:.3f} (theory {1.0 - rho * rho:.3f}).")


# --- real data ---

def _wine_posterior():
    """Logistic regression of 'rated 6 or better' on density and residual sugar for 400 white wines, N(0, 2.5^2) priors."""
    W, white = load_wine()
    i = np.where(white == 1)[0][:400]
    X = np.column_stack([W[k][i] for k in ("density", "residual sugar")])
    X = np.column_stack([np.ones(len(X)), (X - X.mean(axis=0)) / X.std(axis=0)])
    y = (W["quality"][i] >= 6).astype(np.float64)

    def log_p(b):
        eta = X @ b
        return float(y @ eta - np.sum(np.logaddexp(0.0, eta)) - 0.08 * (b @ b))

    def grad(b):
        return X.T @ (y - 1.0 / (1.0 + np.exp(-(X @ b)))) - 0.16 * b

    b = np.zeros(3)
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        prec = (X.T * (p * (1.0 - p))) @ X + 0.16 * np.eye(3)
        b = b + np.linalg.solve(prec, grad(b))
    return log_p, grad, b, np.linalg.inv(prec)


def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    log_p, grad, mode, cov = _wine_posterior()
    mu, sd, hist = m.fit_mean_field_vi(log_p, grad, 3, steps=500, lr=0.03, n_mc=16, seed=0)
    true_sd = np.sqrt(np.diag(cov))
    rho = float(cov[1, 2] / (true_sd[1] * true_sd[2]))
    lab.chart("real_wine", f"Real data: is a white wine rated 6 or better? Posterior SDs (density and sugar coefficients correlate at {rho:.2f})", "coefficient", "posterior SD", kind="bar")
    for name, a, b in zip(("intercept", "density", "residual sugar"), true_sd, sd):
        lab.bar("real_wine", name, float(a), "Laplace approximation (full covariance)")
        lab.bar("real_wine", name, float(b), "mean-field VI")
    lab.metric("Wine: mean-field SD / reference SD for density", float(sd[1] / true_sd[1]), "", f"intercept {sd[0] / true_sd[0]:.2f}; means agree ({mu[1]:.2f} vs {mode[1]:.2f})")
