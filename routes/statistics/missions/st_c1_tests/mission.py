META = dict(
    act=3, n=1, year=1947, title="t-tests, permutation, and power",
    tag="Welch t, permutation & Type M/S errors",
    minutes=18, concepts=["hypothesis_tests"],
    models="A/B testing platforms, clinical trials, and empirical research pipelines",
    brief="""
A p-value answers a narrow question: *if there were no effect at all, how surprising would this difference be?* It does **not** tell you whether a noisy study had enough power, whether heavy tails broke the normality assumption, or how badly a "statistically significant" winner exaggerates the true effect.

Implement four foundational testing primitives from scratch in NumPy:

- `welch_ttest(a, b)` — Welch's unequal-variance t-test using Welch-Satterthwaite degrees of freedom and `t_two_sided_p`.
- `permutation_test(a, b, n_perm=1000, seed=0)` — distribution-free two-sided Monte Carlo permutation test with the Phipson-Smyth `(count + 1) / (n_perm + 1)` correction so a finite simulation never emits an impossible `p = 0`.
- `mann_whitney_u(a, b)` — rank-sum U statistic with average-rank tie correction in the variance.
- `required_sample_size(mde, sigma, alpha=0.05, power=0.8)` — per-arm sample size to detect `mde` at level `alpha` and `power`.

In the experiment, you will trace the power curve, witness **Gelman & Carlin's Type M (exaggeration) and Type S (wrong sign) errors** in underpowered runs, and watch heavy-tailed outliers crush Welch's t-test while Mann-Whitney U holds steady.
""",
    refs=[],
    reads=[
        dict(t="Wasserman, All of Statistics (Ch. 10: Hypothesis Testing)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Gelman & Carlin (2014): Beyond Power Calculations — Assessing Type S and Type M Errors", u="https://journals.sagepub.com/doi/10.1177/1745691614551642"),
        dict(t="Kohavi, Tang & Xu: Trustworthy Online Controlled Experiments", u="https://experimentguide.com/"),
    ],
    hints=[
        "For Welch's test, let `sa2 = var(a, ddof=1) / len(a)` and `sb2 = var(b, ddof=1) / len(b)`. Then `t = (mean(a) - mean(b)) / sqrt(sa2 + sb2)` and `df = (sa2 + sb2)**2 / (sa2**2 / (na - 1) + sb2**2 / (nb - 1))`.",
        "For Mann-Whitney U, rank the concatenated array with `rankdata`, compute `U_a = sum(ranks[:na]) - na*(na+1)/2`, and adjust variance for ties via `tie_term = sum(t**3 - t)` over unique value multiplicities `t`.",
        "For two equal-sized arms with common standard deviation `sigma`, `SE = sigma * sqrt(2 / n)`, so `n = ceil(2 * ((z_{1-alpha/2} + z_{power}) * sigma / mde)**2)`.",
    ],
    predict=[
        dict(
            id="n_req",
            q="For `mde = 0.25`, `sigma = 1.0`, `alpha = 0.05`, and `power = 0.80`, how many users **per arm** does the sample-size formula require?",
            lo=50, hi=500, step=10, start=160, tol=80, unit="users/arm",
        ),
        dict(
            id="type_m",
            q="When a real effect (`true_d = 0.25`) is tested in an underpowered study (`n = 20` per arm, ~11% power), by what factor do the **statistically significant** (`p < 0.05`) results exaggerate the true effect size (Type M error)?",
            lo=1.0, hi=5.0, step=0.1, start=1.5, tol=0.8, unit="×",
        ),
    ],
    knobs=[
        dict(id="true_d", label="True effect size (Cohen's d)", options=[0.15, 0.25, 0.5], default=0.25),
    ],
    goal="Underpowered Type M exaggeration exceeds 2.2× at n = 20 (for d ≤ 0.25), power reaches ≥ 75% at n_req, and Mann-Whitney beats Welch t under heavy-tailed outliers.",
    debrief="""
**Underpowered studies do not merely "miss" real effects—they systematically lie when they hit.**

At `d = 0.25` and `n = 20` per arm, the standard error of the difference is `0.316`, so a result cannot cross `p < 0.05` unless the observed jump exceeds `~0.64`—more than **2.5× larger than reality**. Conditioning on statistical significance acts as a winner's-curse filter: the few noisy draws that clear the bar have an average Type M exaggeration around **3×**, and a non-trivial fraction even clear the bar in the **wrong direction** (Type S error, even worse at `d = 0.15`).

Sizing the test properly (`n ≈ 16 (σ / mde)² ≈ 252` per arm for `d = 0.25`) fixes both problems at once: power crosses 80% and Type M exaggeration drops near `1.1×`.

Finally, the heavy-tailed comparison shows why test choice matters on skewed product metrics (like revenue or session duration): just 5% extreme outliers blow up the sample variance inside Welch's denominator and cut its power dramatically, while rank-based Mann-Whitney U ignores outlier magnitude and stays sharp.

**On real data.** Comparing 96 heart-failure patients who died with 203 who survived, creatinine differs under every test, but the strength varies: Welch's t gives **6e-5** and Mann-Whitney **2e-10**, because ranks are not inflated by a few extreme readings. The permutation p-value stops at **5e-4**, its floor with 2,000 shuffles. Platelets and the CPK enzyme show no clear difference. These are associations in one hospital group, not causes of death.
""",
)
