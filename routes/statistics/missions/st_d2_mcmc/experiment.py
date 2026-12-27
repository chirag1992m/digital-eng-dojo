import numpy as np


def _acf(x, max_lag=40):
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc))
    if var <= 0.0:
        return np.ones(max_lag + 1)
    n = xc.size
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=m)
    ac = np.fft.irfft(f * np.conj(f), n=m)[:max_lag + 1]
    return ac / ac[0]


def run(m, lab, step_size=0.6):
    rho = 0.9
    inv_det = 1.0 / (1.0 - rho * rho)

    def log_prob(x):
        x0, x1 = float(x[0]), float(x[1])
        return -0.5 * inv_det * (x0 * x0 - 2.0 * rho * x0 * x1 + x1 * x1)

    inits = [np.array([-2.5, 2.5]), np.array([2.5, -2.5]), np.array([-2.5, -2.5]), np.array([2.5, 2.5])]
    n_steps = 3000
    burn_in = 500
    grid = [0.05, 0.6, 8.0]
    results = {}

    lab.chart("acf", "Autocorrelation decay across proposal step sizes (ρ = 0.9)", "lag k", "autocorrelation ρ_k",
              ref={"y": 0.0, "label": "zero"})
    lab.chart("ess", "Effective Sample Size per chain (out of 3,000 draws)", "proposal step size", "ESS (draws)", kind="bar")
    lab.chart("scatter", f"2D posterior draws at step_size = {step_size} (chain 1 vs chain 2)", "x₀", "x₁", kind="scatter")

    for idx, s in enumerate(grid):
        lab.status(f"Running 4 MH chains with step_size = {s}", 0.15 + 0.25 * idx)
        chains_x0 = []
        accs = []
        esses = []
        raw_chains = []
        for c_i, x0 in enumerate(inits):
            samples, acc = m.metropolis_hastings(log_prob, x0, step_size=s, n_steps=n_steps, burn_in=burn_in, seed=100 * idx + c_i)
            raw_chains.append(samples)
            chains_x0.append(samples[:, 0])
            accs.append(acc)
            esses.append(m.effective_sample_size(samples[:, 0]))
        chains_arr = np.stack(chains_x0, axis=0)
        rhat = m.split_rhat(chains_arr)
        mean_acc = float(np.mean(accs)) * 100.0
        mean_ess = float(np.mean(esses))
        avg_acf = np.mean([_acf(ch, 40) for ch in chains_x0], axis=0)
        results[s] = dict(acc=mean_acc, ess=mean_ess, rhat=rhat, chains=raw_chains, acf=avg_acf)

        tag = f"step = {s}"
        for lag in range(0, 41, 2):
            lab.point("acf", tag, lag, float(avg_acf[lag]))
        lab.bar("ess", tag, mean_ess, "ESS per chain")

    # Scatter plot for selected step_size (subsampled so plot stays crisp)
    sel = results[step_size]
    for ci in range(2):
        pts = sel["chains"][ci][::8]
        for p in pts:
            lab.point("scatter", f"Chain {ci + 1}", float(p[0]), float(p[1]))

    lab.metric(f"Acceptance (step={step_size})", sel["acc"], "%", f"split-R̂ = {sel['rhat']:.3f}")
    lab.metric(f"ESS / chain (step={step_size})", sel["ess"], "draws", f"out of {n_steps}")
    lab.metric("ESS at step = 0.05", results[0.05]["ess"], "draws", f"acc {results[0.05]['acc']:.1f}%, R̂ {results[0.05]['rhat']:.2f}")
    lab.metric("ESS at step = 0.6", results[0.6]["ess"], "draws", f"acc {results[0.6]['acc']:.1f}%, R̂ {results[0.6]['rhat']:.2f}")
    lab.metric("ESS at step = 8.0", results[8.0]["ess"], "draws", f"acc {results[8.0]['acc']:.1f}%, R̂ {results[8.0]['rhat']:.2f}")

    lab.answer("acc_opt", results[0.6]["acc"])
    lab.answer("ess_tiny", results[0.05]["ess"])

    ok = (sel["rhat"] < 1.05
          and sel["ess"] >= results[0.05]["ess"] * 2.0
          and sel["ess"] >= results[8.0]["ess"] * 1.5)
    lab.goal(ok,
             f"At step_size={step_size}: split-R̂={sel['rhat']:.3f}, ESS={sel['ess']:.1f} (vs {results[0.05]['ess']:.1f} at 0.05 and {results[8.0]['ess']:.1f} at 8.0).")
