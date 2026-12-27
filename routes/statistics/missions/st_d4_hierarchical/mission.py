META = dict(
    act=4, n=4, year=1981,
    title="Partial pooling & the Eight Schools",
    tag="Hierarchical Bayes & shrinkage",
    minutes=18, concepts=["hierarchical"], models="",
    brief="""
Eight high schools ran the same SAT coaching program and reported wildly different effects—from **+28 ± 15** points at School A down to **−3 ± 16** at School C. Should we trust each noisy estimate separately (**no pooling**), lump all schools into a single average (**complete pooling**), or let the data decide how much the schools truly differ?

**Hierarchical Bayes** models each school's true effect `θ_j ~ N(μ, τ²)` around a shared population mean `μ` with between-school heterogeneity `τ`. By integrating out `μ` and `θ_j` in closed form (Gelman BDA3 Ch. 5), you obtain the exact marginal likelihood `p(y | τ)` and perform **partial pooling** via grid integration over `τ`.

Schools with huge standard errors shrink hard toward the group mean; precise schools keep their voice; and the model adapts automatically to whether true heterogeneity `τ` is tiny or huge.
""",
    refs=[],
    reads=[
        dict(t="Gelman et al., Bayesian Data Analysis (BDA3), Ch. 5 (Hierarchical Models)", u="http://www.stat.columbia.edu/~gelman/book/"),
        dict(t="Richard McElreath, Statistical Rethinking, Ch. 13 (Models With Memory)", u="https://xcelab.net/rm/"),
        dict(t="Michael Betancourt, Hierarchical Modeling", u="https://betanalpha.github.io/assets/case_studies/hierarchical_modeling.html"),
        dict(t="Donald Rubin (1981), Estimation in Parallel Randomized Experiments", u="https://doi.org/10.3102/10769986006004377"),
    ],
    hints=[
        "In `complete_pooling`, weight by precision `w_j = 1 / sigma_j**2`: `mu_hat = sum(w * y) / sum(w)` and `se_mu = 1 / sqrt(sum(w))`.",
        "In `partial_pooling_given_tau`, total marginal variance of `y_j` is `v_tot = sigma**2 + tau**2`. Then `V_mu = 1 / sum(1 / v_tot)`, `mu_hat = V_mu * sum(y / v_tot)`, shrinkage weight `B_j = sigma**2 / v_tot`, `theta_mean = (1 - B_j) * y + B_j * mu_hat`, and `theta_var = B_j * tau**2 + (B_j**2) * V_mu`.",
        "In `marginal_log_prob_tau` (BDA3 Eq. 5.21), compute `0.5 * log(V_mu) - 0.5 * sum(log(v_tot)) - 0.5 * sum((y - mu_hat)**2 / v_tot)`. In `hierarchical_eight_schools`, normalize `w_tau` with `logsumexp` and combine posterior variances via the Law of Total Variance: `E[sd² | τ] + Var(E[θ | τ])`.",
    ],
    predict=[
        dict(id="school_a", q="In Rubin's Eight Schools dataset, School A observed **+28 ± 15** points while the pooled average is **+7.7**. After integrating over `τ ∈ [0, 30]` (flat prior), what is School A's hierarchical posterior mean?", lo=6.0, hi=28.0, step=0.5, start=20.0, tol=4.5, unit="pts"),
        dict(id="mse_reduction", q="In a 16-clinic simulation with true between-clinic heterogeneity `τ_true = 6.0` and noisy measurements (`σ_j ∈ [4, 14]`), by what **percentage** does Hierarchical Partial Pooling reduce MSE compared to No Pooling?", lo=0, hi=95, step=1, start=30, tol=18, unit="%"),
    ],
    knobs=[dict(id="tau_true", label="True clinic heterogeneity τ_true", options=[2.0, 6.0, 18.0], default=6.0)],
    goal="School A shrinks from +28 down below +14, and at τ_true = 6.0 hierarchical partial pooling beats both no pooling and complete pooling on MSE.",
    debrief="""
**1. Extreme noisy outliers shrink toward the herd.** School A's `+28` has a huge standard error (`±15`), and the posterior over `τ` puts most of its mass near small-to-moderate heterogeneity (`τ ≈ 5–7`). Partial pooling pulls School A all the way down to **~+11.4** (and cuts its posterior uncertainty nearly in half). Meanwhile, School E (`−1 ± 9`) has smaller noise, so it resists shrinkage more than School H (`+12 ± 18`).

**2. Adaptive regularization without hand-tuning.** Try switching `tau_true` across `2.0`, `6.0`, and `18.0`:
- When `τ_true = 2.0`, clinics are nearly identical—complete pooling shines and no pooling is terrible. Hierarchical Bayes detects small `τ` from `p(y | τ)` and shrinks hard.
- When `τ_true = 18.0`, clinics genuinely differ—complete pooling collapses with massive bias. Hierarchical Bayes infers large `τ` and relaxes shrinkage.
- At `τ_true = 6.0`, partial pooling **strictly beats both extremes**—the Bayesian counterpart of James-Stein shrinkage, extended cleanly to unequal variances.
""")
