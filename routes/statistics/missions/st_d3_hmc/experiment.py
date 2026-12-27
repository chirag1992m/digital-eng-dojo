import math
import numpy as np
from stat_lab.real import load_heart


def _ess(chain):
    x = np.asarray(chain, dtype=np.float64)
    n = x.size
    xc = x - np.mean(x)
    if float(np.dot(xc, xc)) <= 0.0:
        return 1.0
    m = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(xc, n=m)
    ac = np.fft.irfft(fx * np.conj(fx), n=m)[:n]
    rho = ac / ac[0]
    pair_sum = 0.0
    k = 0
    while 2 * k + 1 < n:
        pk = float(rho[2 * k] + rho[2 * k + 1])
        if pk <= 0.0:
            break
        pair_sum += pk
        k += 1
    tau = max(1.0, -1.0 + 2.0 * pair_sum)
    return float(min(n, max(1.0, n / tau)))


def _rwmh(log_prob, init, step_size, n_steps, burn_in=500, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(init, dtype=np.float64).copy()
    d = x.shape[0]
    out = np.empty((n_steps, d), dtype=np.float64)
    cur = float(log_prob(x))
    acc = 0
    for t in range(burn_in + n_steps):
        prop = x + rng.normal(0.0, step_size, size=d)
        lp = float(log_prob(prop))
        la = lp - cur
        if math.isfinite(lp) and (la >= 0.0 or math.log(max(rng.random(), 1e-300)) < la):
            x, cur = prop, lp
            if t >= burn_in:
                acc += 1
        if t >= burn_in:
            out[t - burn_in] = x
    return out, float(acc / max(1, n_steps))


def run(m, lab, n_leapfrog=12):
    # Target 1: Strongly correlated 2D Gaussian (rho = 0.96, scales 1.0 and 2.5 => condition number ~10.3)
    rho = 0.96
    s0, s1 = 1.0, 2.5
    cov = np.array([[s0 * s0, rho * s0 * s1], [rho * s0 * s1, s1 * s1]], dtype=np.float64)
    prec = np.linalg.inv(cov)

    def gauss_lp(q):
        return -0.5 * float(q @ prec @ q)

    def gauss_grad(q):
        return -(prec @ q)

    budget = 12000
    eps = 0.28

    lab.status("Running tuned Random-Walk MH baseline on ρ = 0.96 Gaussian", 0.15)
    rw_samples, rw_acc = _rwmh(gauss_lp, np.array([-1.5, -3.5]), step_size=0.34, n_steps=budget, burn_in=1000, seed=1)
    rw_ess = 0.5 * (_ess(rw_samples[:, 0]) + _ess(rw_samples[:, 1]))
    rw_ess_per_k = rw_ess / (budget / 1000.0)

    lab.chart("ess_bar", "Effective Sample Size per 1,000 density/gradient evaluations (ρ = 0.96)",
              "sampler", "ESS per 1,000 evals", kind="bar")
    lab.bar("ess_bar", "Random-Walk MH (tuned)", rw_ess_per_k, "ESS / 1k evals")

    hmc_stats = {}
    for idx, L in enumerate([3, 12, 25]):
        lab.status(f"Running HMC with n_leapfrog = {L} at matched evaluation budget", 0.30 + 0.15 * idx)
        n_draws = budget // (L + 1)
        samples, acc = m.hmc_sample(gauss_lp, gauss_grad, np.array([-1.5, -3.5]),
                                    eps=eps, n_leapfrog=L, n_samples=n_draws, burn_in=100, seed=10 + idx)
        ess_val = 0.5 * (_ess(samples[:, 0]) + _ess(samples[:, 1]))
        ess_per_k = ess_val / (budget / 1000.0)
        hmc_stats[L] = dict(samples=samples, acc=acc * 100.0, ess=ess_val, ess_per_k=ess_per_k)
        lab.bar("ess_bar", f"HMC (L = {L})", ess_per_k, "ESS / 1k evals")

    # Trace comparison along x0 vs cumulative evaluation count (first 2,000 evals)
    lab.chart("trace", f"Exploration of x₀ over first 2,000 evaluations (HMC L={n_leapfrog} vs RWMH)",
              "cumulative evaluations", "x₀", ref={"y": 0.0, "label": "mean"})
    for step_eval in range(0, 2000, 20):
        lab.point("trace", "Random-Walk MH", step_eval, float(rw_samples[step_eval, 0]))
    sel = hmc_stats[n_leapfrog]
    cost = n_leapfrog + 1
    for i in range(min(len(sel["samples"]), 2000 // cost)):
        lab.point("trace", f"HMC (L = {n_leapfrog})", i * cost, float(sel["samples"][i, 0]))

    # Target 2: Curved Rosenbrock banana posterior with matched 3,600-eval budget
    lab.status("Sampling curved banana posterior (HMC vs RWMH, matched 3,600 evals)", 0.78)
    b, s_ban, v0 = 0.7, 0.22, 1.44

    def ban_lp(q):
        q0, q1 = float(q[0]), float(q[1])
        r = q1 - b * (q0 * q0 - v0)
        return -0.5 * (q0 * q0 / v0) - 0.5 * (r * r) / (s_ban * s_ban)

    def ban_grad(q):
        q0, q1 = float(q[0]), float(q[1])
        r = q1 - b * (q0 * q0 - v0)
        g0 = -q0 / v0 + (2.0 * b * q0 * r) / (s_ban * s_ban)
        g1 = -r / (s_ban * s_ban)
        return np.array([g0, g1])

    ban_budget = 3600
    ban_hmc_n = ban_budget // (n_leapfrog + 1)
    ban_hmc, ban_acc = m.hmc_sample(ban_lp, ban_grad, np.array([-1.6, 0.8]),
                                    eps=0.06, n_leapfrog=n_leapfrog, n_samples=ban_hmc_n, burn_in=80, seed=5)
    ban_rw, _ = _rwmh(ban_lp, np.array([-1.6, 0.8]), step_size=0.22, n_steps=ban_budget, burn_in=400, seed=5)

    lab.chart("banana", "Curved banana posterior (matched 3,600 evaluations)", "q₀", "q₁", kind="scatter")
    for p in ban_rw[::18]:
        lab.point("banana", "Random-Walk MH", float(p[0]), float(p[1]))
    stride = max(1, len(ban_hmc) // 200)
    for p in ban_hmc[::stride]:
        lab.point("banana", f"HMC (L = {n_leapfrog})", float(p[0]), float(p[1]))

    ratio_sel = sel["ess_per_k"] / max(rw_ess_per_k, 1e-9)
    ratio_12 = hmc_stats[12]["ess_per_k"] / max(rw_ess_per_k, 1e-9)

    lab.metric(f"HMC ESS / 1k evals (L={n_leapfrog})", sel["ess_per_k"], "ESS/1k", f"{ratio_sel:.1f}× RWMH")
    lab.metric("RWMH ESS / 1k evals", rw_ess_per_k, "ESS/1k", f"acc {rw_acc * 100:.1f}%")
    lab.metric(f"HMC acceptance (L={n_leapfrog})", sel["acc"], "%", "ρ = 0.96 Gaussian")
    lab.metric("Banana q₀ spread (HMC)", float(np.std(ban_hmc[:, 0])), "", f"true SD = {math.sqrt(v0):.2f} (RWMH = {np.std(ban_rw[:, 0]):.2f})")
    lab.metric("Banana acceptance (HMC)", ban_acc * 100.0, "%", f"eps = 0.06, L = {n_leapfrog}")

    _real_data(m, lab)
    lab.answer("hmc_ratio", ratio_12)
    lab.answer("hmc_acc", hmc_stats[12]["acc"])
    lab.goal(ratio_sel >= 5.0 and sel["acc"] > 70.0,
             f"HMC (L={n_leapfrog}) achieved {ratio_sel:.1f}× RWMH ESS/eval ({sel['ess_per_k']:.1f} vs {rw_ess_per_k:.1f}) at {sel['acc']:.1f}% acceptance.")


# --- real data ---

def _heart_posterior(names):
    """Logistic regression of death on standardized predictors with N(0, 2.5^2) priors: log density, gradient, mode, covariance."""
    H = load_heart()
    X = np.column_stack([H[n] for n in names])
    X = np.column_stack([np.ones(len(X)), (X - X.mean(axis=0)) / X.std(axis=0)])
    y = H["DEATH_EVENT"]

    def log_p(b):
        eta = X @ b
        return float(y @ eta - np.sum(np.logaddexp(0.0, eta)) - 0.08 * (b @ b))

    def grad(b):
        return X.T @ (y - 1.0 / (1.0 + np.exp(-(X @ b)))) - 0.16 * b

    b = np.zeros(X.shape[1])
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        prec = (X.T * (p * (1.0 - p))) @ X + 0.16 * np.eye(len(b))
        b = b + np.linalg.solve(prec, grad(b))
    return log_p, grad, b, np.linalg.inv(prec)


def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    log_p, grad, mode, cov = _heart_posterior(["ejection_fraction", "serum_creatinine", "age", "serum_sodium", "creatinine_phosphokinase", "platelets", "diabetes", "smoking"])
    lab.chart("real_heart", "Real data: heart-failure mortality, 9-parameter logistic posterior", "leapfrog steps L (step size 0.08)", "lag-1 autocorrelation of draws")
    out = {}
    for L in (1, 2, 4, 8, 16):
        s, acc = m.hmc_sample(log_p, grad, mode, 0.08, L, 500, burn_in=50, seed=0)
        c = s[:, 1] - s[:, 1].mean()
        out[L] = (float(c[1:] @ c[:-1] / (c @ c)), acc, s)
        lab.point("real_heart", "ejection fraction coefficient", L, out[L][0])
    s = out[16][2]
    lab.metric("Heart failure: ejection fraction coefficient", float(s[:, 1].mean()), "log-odds per SD", f"95% interval {np.quantile(s[:, 1], 0.025):.2f} to {np.quantile(s[:, 1], 0.975):.2f}; {100 * out[16][1]:.0f}% accepted at L = 16")
    lab.metric("Heart failure: lag-1 autocorrelation at L = 16", out[16][0], "", f"L = 1 gives {out[1][0]:.2f}")
