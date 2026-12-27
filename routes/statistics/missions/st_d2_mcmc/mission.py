META = dict(
    act=4, n=2, year=1953,
    title="Walk the posterior with Metropolis-Hastings",
    tag="Metropolis-Hastings, ESS & split R-hat",
    minutes=18, concepts=["mcmc"], models="",
    brief="""
Most real posteriors have no conjugate closed form—the normalizing constant `p(y)` is an intractable integral. **Metropolis-Hastings** sidesteps it completely by taking ratios `p(x') / p(x)` where the normalizing constant cancels out.

Implement a symmetric Gaussian random-walk **Metropolis-Hastings** sampler in log-space, plus the two diagnostics every Bayesian workflow needs: **Effective Sample Size (ESS)** via Geyer's initial positive sequence and **Gelman-Rubin split-R̂** across multiple chains.

Never trust acceptance rate alone. A tiny proposal step accepts >90% of moves yet crawls like molasses with almost zero independent information; a huge step rejects almost everything and stalls in place.
""",
    refs=[],
    reads=[
        dict(t="Gelman et al., Bayesian Data Analysis (BDA3), Ch. 11 (Markov Chain Simulation)", u="http://www.stat.columbia.edu/~gelman/book/"),
        dict(t="Richard McElreath, Statistical Rethinking, Ch. 9 (MCMC)", u="https://xcelab.net/rm/"),
        dict(t="Metropolis et al. (1953), Equation of State Calculations by Fast Computing Machines", u="https://doi.org/10.1063/1.1699114"),
        dict(t="W. K. Hastings (1970), Monte Carlo Sampling Methods Using Markov Chains", u="https://doi.org/10.1093/biomet/57.1.97"),
    ],
    hints=[
        "In `metropolis_hastings`, propose `prop = x + rng.normal(0.0, step_size, size=x.shape)` and accept when `log_alpha = prop_lp - cur_lp` satisfies `log_alpha >= 0` or `math.log(rng.random()) < log_alpha`.",
        "For `effective_sample_size`, compute the autocorrelation `rho` via FFT (`irfft(|rfft(x_centered, n=m)|^2)[:n] / acf[0]`), sum consecutive pairs `P_k = rho[2k] + rho[2k+1]` while `P_k > 0`, and compute `tau = -1 + 2 * sum(P_k)` so `ESS = N / tau`.",
        "For `split_rhat`, split each of the `M` chains into two halves of length `n = N // 2` (`2M` half-chains total). Compute between-chain variance `B = n * var(half_means, ddof=1)` and within-chain variance `W = mean(var(halves, axis=1, ddof=1))`, then `sqrt(((n - 1)/n * W + B/n) / W)`.",
    ],
    predict=[
        dict(id="acc_opt", q="On a correlated 2D Gaussian (`ρ = 0.9`), what is the random-walk Metropolis-Hastings **acceptance rate** at the tuned step size `step_size = 0.6`?", lo=5, hi=95, step=1, start=55, tol=16, unit="%"),
        dict(id="ess_tiny", q="At `step_size = 0.05`, acceptance is > 90%—which sounds great at first glance. Out of **3,000** post-burn-in draws per chain, what is the **Effective Sample Size (ESS)** per chain?", lo=1, hi=400, step=2, start=120, tol=35, unit="draws"),
    ],
    knobs=[dict(id="step_size", label="Proposal step size σ", options=[0.05, 0.6, 8.0], default=0.6)],
    goal="The selected step size achieves split-R̂ < 1.05 and beats both the tiny (0.05) and huge (8.0) proposals on ESS.",
    debrief="""
**1. High acceptance is a trap.** At `step_size = 0.05`, the sampler accepts over 90% of proposals, yet the autocorrelation barely decays over 40 lags and 3,000 draws yield only a handful of effective independent samples (and split-R̂ stays well above 1.05 because chains barely cross the posterior).

**2. Huge steps stall just as badly.** At `step_size = 8.0`, proposals routinely jump off the narrow diagonal ridge (`ρ = 0.9`), acceptance collapses to a few percent, and the chain stays frozen at the same point for dozens of steps at a time.

**3. The Goldilocks zone.** At `step_size = 0.6`, acceptance lands right near the classical Roberts–Gelman–Gilks target (~25–45% in low dimensions), autocorrelation decays rapidly, split-R̂ drops below `1.02`, and ESS jumps by an order of magnitude. Still, correlated ridges remain hard for random-walk MH—the exact motivation for Hamiltonian Monte Carlo next.

**On real data.** For a real posterior, how heart function relates to dying among 299 heart-failure patients, step size 0.2 is near the best and gives split-R̂ **1.007**. One standard deviation more ejection fraction goes with **0.82** lower log-odds of death (95% interval 0.52 to 1.14 lower). At step 0.01, **94%** of proposals are accepted and split-R̂ is **2.8**: the chains hardly moved. High acceptance is not a sign of health.
""")
