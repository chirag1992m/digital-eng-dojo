META = dict(
    act=4, n=6, kind="incident", run_any=True, year=2020,
    title="The sampler that never left one mode",
    tag="Debug a Bayesian MCMC & selection pipeline",
    minutes=18, concepts=["debugging"], models="",
    brief="""
**What we know.** Our Bayesian inference pipeline passes every smoke check—traces look smooth, acceptance is ~55%, split-R̂ prints `1.00`, and WAIC picks a crisp high-scoring model. Yet in production every rate estimate comes back **~33% too low**, bimodal chains pass convergence checks unnoticed, and model selection always picks the most complex polynomial.

Run the experiment first to compare this code against the healthy pipeline. Diagnose the primary cause of the biased posterior mean, then find and fix **all three** silent bugs so every test passes.
""",
    refs=[],
    reads=[
        dict(t="W. K. Hastings (1970), Monte Carlo Sampling Methods Using Markov Chains", u="https://doi.org/10.1093/biomet/57.1.97"),
        dict(t="Vehtari et al. (2021), Rank-Normalization, Folding, and Localization: An Improved R-hat", u="https://arxiv.org/abs/1903.08008"),
        dict(t="Gelman, Hwang & Vehtari (2014), Understanding Predictive Information Criteria for Bayesian Models (WAIC)", u="https://arxiv.org/abs/1307.5928"),
    ],
    hints=[
        "In `lognormal_mh`, the multiplicative proposal `x_prop = x * exp(z)` is **asymmetric**: `q(x' | x) ∝ 1 / x'`, so the Hastings ratio `q(x | x') / q(x' | x)` equals `x' / x`. Missing `+ log(x_prop) - log(x)` targets `p(x) / x` instead of `p(x)`!",
        "In `compute_split_rhat`, check two things: are the chains actually split into halves (`2M` half-chains of length `n = N // 2`), and is between-chain variance `B` multiplied by `n` (`B = n * var(means, ddof=1)`)?",
        "In `select_model_waic`, `lppd` alone is just in-sample fit—more parameters always increase it. Subtract the effective parameter penalty `p_waic = sum_i Var_s(log p(y_i | theta_s))` to get `elpd_waic = lppd - p_waic`.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why is the posterior mean of the positive rate parameter systematically biased ~33% too low?",
            options=[
                "The burn-in period is too short for the chain to reach the target mode",
                "The asymmetric log-normal proposal omits the Hastings Jacobian correction log(x_prop) - log(x)",
                "The Gamma log-target is missing its normalizing constant",
                "The random seed correlates consecutive proposals",
            ],
        )
    ],
    knobs=[dict(id="proposal_sigma", label="Log-normal proposal σ", options=[0.2, 0.5, 1.0], default=0.5)],
    debrief="""
**1. Missing Hastings correction in `lognormal_mh`.** A multiplicative proposal `x' = x * exp(z)` has density `q(x' | x) ∝ 1 / x'`, which is *not* symmetric! Without adding `log(q(x | x') / q(x' | x)) = log(x') - log(x)` to `log_alpha`, detailed balance converges to `π(x) / x` instead of `π(x)`. On `Gamma(shape=3, rate=0.5)` (true mean `6.0`), the broken sampler silently converges to `Gamma(2, 0.5)` (mean `4.0`) at **every** proposal step size `σ`!

**2. Broken `compute_split_rhat`.** Forgetting both to split chains in half and to multiply `var(means)` by `n` shrinks the between-chain term by `1/n`. Even when chains are frozen in completely separate modes (`-3` vs `+3`) or drifting monotonically, the broken diagnostic reassuringly prints `R̂ ≈ 1.00–1.02`.

**3. Missing `p_waic` penalty in `select_model_waic`.** Returning raw in-sample `lppd` ignores model complexity, so an overfit degree-10 polynomial always beats the true quadratic. Subtracting `p_waic = sum_i Var_s(log p(y_i | θ_s))` restores out-of-sample predictive accuracy and selects `degree = 2`.

**On real data.** The missing correction matters most when data are scarce. Only 6 earthquakes of magnitude 7+ struck in the first 90 days of 2023, so the exact posterior mean is **2.00** a month. The fixed sampler gives **2.00**; the broken one gives **1.67**. Dropping the Jacobian acts like quietly deleting one of the six earthquakes.
""")
