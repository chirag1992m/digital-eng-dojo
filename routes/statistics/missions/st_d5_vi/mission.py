META = dict(
    act=4, n=5, year=1999,
    title="Optimize instead of sample",
    tag="Mean-field Variational Inference & ELBO",
    minutes=18, concepts=["vi"], models="",
    brief="""
MCMC samples asymptotically from the exact posterior, but every gradient step can be expensive when datasets have millions of rows. **Variational Inference (VI)** turns Bayesian inference into **optimization**: pick a tractable family `q(z)` and maximize the **Evidence Lower Bound (ELBO)** so `q(z)` hugs the target `p(z)` as closely as possible in reverse KL divergence `KL(q || p)`.

Implement the exact analytical Gaussian ELBO for a factorized (mean-field) Gaussian `q(z) = ∏ N(μ_i, s_i²)`, the unbiased Monte Carlo **reparameterization trick** gradient (`z = μ + s ⊙ ε`), and an iterative mean-field VI optimizer.

Then watch mean-field VI's famous trade-off play out as posterior correlation `ρ` rises from `0.0` to `0.95`: the posterior mean stays dead-on accurate, while the fitted marginal variance collapses to `1 − ρ²` of the truth.
""",
    refs=[],
    reads=[
        dict(t="Blei, Kucukelbir & McAuliffe (2017), Variational Inference: A Review for Statisticians", u="https://arxiv.org/abs/1601.00670"),
        dict(t="Christopher Bishop, Pattern Recognition and Machine Learning (PRML), Ch. 10", u="https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
        dict(t="Lilian Weng (Lil'Log), From Autoencoder to Beta-VAE", u="https://lilianweng.github.io/posts/2018-08-12-vae/"),
    ],
    hints=[
        "In `gaussian_elbo_exact`, use `E_q[(z - m)^T Λ (z - m)] = (μ - m)^T Λ (μ - m) + sum(diag(Λ) * exp(2 * log_sd))`. The `-(d/2) log(2π)` from `log p` and `+(d/2) log(2π)` from `H(q)` cancel, leaving `0.5 * logdet(Λ) - 0.5 * quad - 0.5 * sum(diag(Λ) * s²) + 0.5 * d + sum(log_sd)`.",
        "In `mc_elbo_and_grad`, transform `z = mu_q + sd_q * eps` where `sd_q = exp(log_sd_q)`. By the chain rule, `∂ELBO/∂mu_q = mean(∇log p(z))` and `∂ELBO/∂log_sd_q = mean(∇log p(z) * (sd_q * eps)) + 1` (the `+1` comes from the Gaussian entropy `H(q)`).",
        "In `fit_mean_field_vi`, run stochastic gradient ascent (Adam works cleanly across high curvature) using fresh `eps ~ N(0, I)` of shape `(n_mc, d)` each step, recording the ELBO history and returning `(mu_q, np.exp(log_sd_q), history)`.",
    ],
    predict=[
        dict(id="var_ratio", q="For a 2D correlated Gaussian with true marginal variance `1.0` and correlation `ρ = 0.9`, what is mean-field VI's fitted **marginal variance** (as a fraction of the true variance `1.0`)?", lo=0.05, hi=1.05, step=0.01, start=0.60, tol=0.14, unit="×"),
        dict(id="mean_err", q="At the same high correlation `ρ = 0.9`, what is the **Euclidean error** `‖μ_q − μ_true‖₂` of mean-field VI's posterior mean?", lo=0.0, hi=1.0, step=0.01, start=0.35, tol=0.14, unit=""),
    ],
    knobs=[dict(id="rho", label="Target correlation ρ", options=[0.0, 0.7, 0.9], default=0.9)],
    goal="ELBO converges within 0.06 nats of the analytical mean-field ceiling, mean error is < 0.10, and fitted marginal variance tracks 1 − ρ² within 0.06.",
    debrief="""
**1. Exact mean, crushed uncertainty.** Maximizing ELBO minimizes **reverse KL** `KL(q || p) = E_q[log q - log p]`, which heavily penalizes placing mass where `p(z)` is small. Forced to use axis-aligned contours on a tilted Gaussian ridge, `q(z)` centers right on the true mean (`error ≈ 0.02`) and shrinks its width to fit inside the *narrowest* cross-section: `s_i² = 1 / Λ_ii = 1 − ρ²`.

**2. At `ρ = 0.9`, uncertainty collapses by more than 5×.** The true marginal variance is `1.0`, yet mean-field VI reports `1 − 0.9² = 0.19` (a 95% credible interval less than half as wide as the truth!). At `ρ = 0.95`, it shrinks to just `0.0975`—a 10× underestimate of variance!

**3. Why this matters in practice.** Mean-field VI is blazingly fast and often gives great point predictions (means), which is why it powers VAEs and huge topic models. Whenever downstream decisions depend on calibrated uncertainty intervals across correlated parameters, you need either full-rank / normalizing-flow variational families or MCMC/HMC.

**On real data.** In real white wines, sugar and density move together, so their coefficients have posterior correlation **−0.90**. Mean-field VI gets the *means* right (−0.81 against −0.80 for density) but reports only **58%** of the reference standard deviation. If you used it to decide whether density matters, you would be far too sure.
""")
