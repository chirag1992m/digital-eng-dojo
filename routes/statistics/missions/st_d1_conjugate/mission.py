META = dict(
    act=4, n=1, year=1961,
    title="Priors that update in closed form",
    tag="Beta-Binomial, Gamma-Poisson & Normal-Normal",
    minutes=15, concepts=["conjugate"], models="",
    brief="""
When a prior and likelihood form a **conjugate pair**, Bayes' rule reduces from a high-dimensional integral to two lines of arithmetic: add sufficient statistics to the prior hyperparameters.

Build the three workhorse conjugate updates—**Beta-Binomial** for proportions, **Gamma-Poisson** for event rates, and **Normal-Normal** for precision-weighted means—plus the **Beta-Binomial posterior predictive** distribution.

Notice what conjugacy makes transparent: every posterior mean is a convex combination of the prior mean and the data MLE, weighted by effective sample size. And integrating over parameter uncertainty—rather than plugging in the MLE—solves Laplace's classic zero-failure problem when `n` is small.
""",
    refs=[],
    reads=[
        dict(t="Gelman et al., Bayesian Data Analysis (BDA3), Ch. 2", u="http://www.stat.columbia.edu/~gelman/book/"),
        dict(t="Allen Downey, Think Bayes (2nd ed.)", u="https://allendowney.github.io/ThinkBayes2/"),
        dict(t="Jake VanderPlas, Frequentism and Bayesianism: A Practical Introduction", u="https://jakevdp.github.io/blog/2014/03/11/frequentism-and-bayesianism-a-practical-intro/"),
    ],
    hints=[
        "For Beta-Binomial, `alpha_post = alpha + successes` and `beta_post = beta + (trials - successes)`. Use `beta_ppf(0.025, alpha_post, beta_post)` and `beta_ppf(0.975, ...)` from `stat_lab.math_utils` for the 95% credible interval.",
        "For Normal-Normal, add precisions (`1 / var0 + n / obs_var`), invert to get `var_post`, then compute `var_post * (mu0 / var0 + sum(x) / obs_var)`. For Gamma-Poisson, add `sum(counts)` to `shape` and `len(counts)` to `rate`.",
        "For Beta-Binomial posterior predictive, work in log space: `log_comb = log_gamma(n_new + 1) - log_gamma(k_new + 1) - log_gamma(n_new - k_new + 1)`, then add `log_beta(alpha_post + k_new, beta_post + n_new - k_new) - log_beta(alpha_post, beta_post)` and exponentiate.",
    ],
    predict=[
        dict(id="wrong_n200", q="A skeptical prior (`prior_strength = 10`) starts centered at `0.20`, while the true coin probability is `0.65`. After **200 flips**, what is the skeptical prior's posterior mean?", lo=0.20, hi=0.85, step=0.01, start=0.45, tol=0.10, unit=""),
        dict(id="pred_fail", q="A brand-new service succeeds on its first **5 out of 5** requests (plug-in MLE predicts 0% failure risk). Starting from a uniform `Beta(1, 1)` prior, what is the **posterior predictive probability of at least 1 failure** in the next 10 requests?", lo=0, hi=100, step=1, start=20, tol=20, unit="%"),
    ],
    knobs=[dict(id="prior_strength", label="Prior pseudo-count (α + β)", options=[2, 10, 40], default=10)],
    goal="By n = 200 flips, the skeptical (0.20) and weak (0.50) posteriors converge within 0.04, and after 5/5 successes the posterior predictive puts > 50% probability on at least one failure in the next 10 trials.",
    debrief="""
**1. Prior + data is an exact tug-of-war.** Writing the Beta posterior mean as `(α + k) / (α + β + n)` reveals that `α + β` is literally a prior pseudo-sample size. With `prior_strength = 10`, a wrong prior centered at `0.20` pulls strongly at `n = 5`, yet by `n = 200` the data outweigh it 20-to-1 and both priors merge onto the same posterior. Try cranking `prior_strength` to `40` to see how much slower a stubborn prior yields.

**2. Sequential updating equals batch updating.** Updating one coin flip at a time—feeding yesterday's posterior as today's prior—produces the exact same distribution as processing all 200 flips in one shot. Bayes' rule is invariant to how data are partitioned.

**3. Plug-in MLE is dangerously overconfident on small `n`.** After 5/5 successes, the MLE `p̂ = 1.0` assigns **0%** probability to seeing any failure in the next 10 trials. Integrating over the `Beta(6, 1)` posterior yields `P(all 10 succeed) = 6/16 = 37.5%`, leaving a **62.5%** chance of at least one failure—Laplace's rule of succession generalized to multiple future trials.

**On real data.** With 20 random calls from each month of a real bank campaign, the prior helps and hurts. In the 8 ordinary months it cuts the typical error from **7.8** to **4.3** points, and the 95% intervals cover the truth **98%** of the time. In March, September, October and December, conversion is really 44% to 52%. There the prior drags estimates down, the error grows from **10.8** to **19.6** points, and coverage falls to **24%**. A credible interval is only as good as the belief that every month comes from the same population.
""")
