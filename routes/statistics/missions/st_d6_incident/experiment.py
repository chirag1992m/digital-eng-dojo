import math
import pathlib
import numpy as np
from stat_lab.real import load_quakes
from engine.harness import load_module

CAUSE = "The asymmetric log-normal proposal omits the Hastings Jacobian correction log(x_prop) - log(x)"


def _poly_log_lik(x, y, deg, sigma_y=0.5, seed=0):
    rng = np.random.default_rng(seed)
    xs = x / 1.5
    raw = np.vstack([xs ** k for k in range(deg + 1)]).T
    q_mat, _ = np.linalg.qr(raw)
    Phi = q_mat * math.sqrt(x.size)
    prec = 0.01 * np.eye(deg + 1) + (Phi.T @ Phi) / (sigma_y ** 2)
    cov = np.linalg.inv(prec)
    mean = cov @ (Phi.T @ y) / (sigma_y ** 2)
    draws = rng.multivariate_normal(mean, cov, size=400)
    resid = y[None, :] - draws @ Phi.T
    return -0.5 * math.log(2.0 * math.pi * sigma_y * sigma_y) - 0.5 * (resid / sigma_y) ** 2


def run(m, lab, proposal_sigma=0.5):
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_d6")

    # 1. Positive-parameter MCMC on Gamma(shape=3.0, rate=0.5), true mean = 6.0
    shape, rate = 3.0, 0.5
    true_mean = shape / rate
    log_target = lambda x: (shape - 1.0) * math.log(x) - rate * x if x > 0.0 else -math.inf

    lab.chart("posterior", f"Running posterior mean on Gamma(3, 0.5) (proposal σ = {proposal_sigma})",
              "post-burn-in iteration", "cumulative mean",
              ref={"y": true_mean, "label": "true mean"})
    lab.chart("rhat", "Convergence diagnostic (split-R̂) across 3 chain scenarios",
              "chain scenario", "reported R̂", kind="bar",
              ref={"y": 1.05, "label": "alarm threshold"})
    lab.chart("waic", "Model selection score across polynomial degrees (true degree = 2)",
              "polynomial degree", "reported WAIC score (higher is better)")

    res_mean = {}
    for name, mod in (("this code", m), ("healthy pipeline", good)):
        lab.status(f"Running log-normal MH: {name}", 0.2 if name == "this code" else 0.45)
        samples, acc = mod.lognormal_mh(log_target, x0=5.0, sigma=proposal_sigma, n_steps=5000, seed=7, burn_in=300)
        cum = np.cumsum(samples) / np.arange(1, samples.size + 1)
        for step in range(100, samples.size + 1, 100):
            lab.point("posterior", name, step, float(cum[step - 1]))
        res_mean[name] = (float(np.mean(samples)), acc * 100.0)

    # 2. Split-R-hat diagnostic on converged, bimodal stuck, and drifting chains
    lab.status("Testing split-R̂ on converged, stuck-mode, and drifting chains", 0.65)
    rng = np.random.default_rng(19)
    ch_ok = rng.normal(0.0, 1.0, size=(4, 1000))
    ch_stuck = rng.normal(0.0, 0.5, size=(4, 1000))
    ch_stuck[:2] -= 3.0
    ch_stuck[2:] += 3.0
    ch_drift = np.linspace(-3.0, 3.0, 1000)[None, :] + rng.normal(0.0, 0.5, size=(4, 1000))

    rhat_res = {}
    for name, mod in (("this code", m), ("healthy pipeline", good)):
        r_ok = mod.compute_split_rhat(ch_ok)
        r_st = mod.compute_split_rhat(ch_stuck)
        r_dr = mod.compute_split_rhat(ch_drift)
        rhat_res[name] = (r_ok, r_st, r_dr)
        lab.bar("rhat", "Converged", r_ok, name)
        lab.bar("rhat", "Stuck in 2 modes", r_st, name)
        lab.bar("rhat", "Drifting trend", r_dr, name)

    # 3. WAIC model selection across polynomial degrees (true degree = 2)
    lab.status("Scoring polynomial models (degree 1..10) with WAIC", 0.85)
    rng_y = np.random.default_rng(5)
    x = np.linspace(-1.5, 1.5, 24)
    y = 1.0 - 0.8 * x + 1.4 * (x ** 2) + rng_y.normal(0.0, 0.5, size=x.size)
    degrees = [1, 2, 4, 7, 10]
    ll_mats = {d: _poly_log_lik(x, y, d, sigma_y=0.5, seed=30 + d) for d in degrees}

    best_deg = {}
    for name, mod in (("this code", m), ("healthy pipeline", good)):
        scores = {}
        for d in degrees:
            sc = mod.select_model_waic(ll_mats[d])
            scores[d] = sc
            lab.point("waic", name, d, sc)
        best_deg[name] = max(degrees, key=lambda d: scores[d])

    m_cur, acc_cur = res_mean["this code"]
    m_good, acc_good = res_mean["healthy pipeline"]
    lab.metric("Posterior mean (this code)", m_cur, "", f"true = {true_mean:.1f}, acc = {acc_cur:.1f}%")
    lab.metric("Posterior mean (healthy)", m_good, "", f"true = {true_mean:.1f}, acc = {acc_good:.1f}%")
    lab.metric("Split-R̂ on stuck modes", rhat_res["this code"][1], "", f"healthy = {rhat_res['healthy pipeline'][1]:.2f}")
    lab.metric("Split-R̂ on drifting chains", rhat_res["this code"][2], "", f"healthy = {rhat_res['healthy pipeline'][2]:.2f}")
    lab.metric("WAIC chosen degree", best_deg["this code"], "", f"healthy = {best_deg['healthy pipeline']} (true = 2)")

    _real_data(m, lab)
    lab.answer("cause", CAUSE)


# --- real data ---

def _real_data(m, lab):
    """The same functions on a real public dataset."""
    lab.status("Running on real data", 0.95)
    good = load_module(pathlib.Path(__file__).resolve().parent / "solution.py", "healthy_st_d6_real")
    day, mag = load_quakes()
    n, T = int(np.sum((mag >= 7.0) & (day < 90.0))), 3.0
    log_post = lambda r: (n - 1.0) * math.log(r) - T * r if r > 0.0 else -math.inf
    exact = n / T
    lab.chart("real_quakes", f"Real data: monthly rate of magnitude 7+ earthquakes, given {n} in the first 90 days of 2023", "pipeline", "posterior mean rate per month", kind="bar",
              ref={"y": exact, "label": f"exact posterior mean {exact:.2f}"})
    out = {}
    for name, mod in (("this code", m), ("healthy pipeline", good)):
        out[name] = float(np.mean(mod.lognormal_mh(log_post, x0=exact, sigma=0.5, n_steps=12000, seed=3, burn_in=300)[0]))
        lab.bar("real_quakes", name, out[name], "posterior mean")
    lab.metric("Magnitude 7+ rate (this code)", out["this code"], "per month", f"healthy = {out['healthy pipeline']:.2f}, exact = {exact:.2f}")
