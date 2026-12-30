META = dict(
    act=2, n=2, year=1979, title="Resample the world you have", tag="Bootstrap CIs & jackknife bias",
    minutes=20, concepts=["bootstrap"], models="",
    brief="""
Normal-theory confidence intervals lean on symmetry and large `n`. When your sample is small and right-skewed—like latency, revenue, or log-normal payouts—the normal interval misses the heavy tail and under-covers.

Efron's **bootstrap** treats the empirical sample as a stand-in for the population and resamples **with replacement** of exact size `n`. You will implement three bootstrap intervals—**percentile**, **basic (pivotal)**, and **studentized bootstrap-t** (which uses an inner bootstrap to estimate the standard error of each outer replicate)—plus the leave-one-out **jackknife** for bias correction and standard error.
""",
    refs=[],
    reads=[
        dict(t="Efron (1979) Bootstrap Methods: Another Look at the Jackknife", u="https://projecteuclid.org/journals/annals-of-statistics/volume-7/issue-1/Bootstrap-Methods-Another-Look-at-the-Jackknife/10.1214/aos/1176344552.full"),
        dict(t="Efron & Hastie — Computer Age Statistical Inference, Ch. 10–11", u="https://hastie.su.domains/CASI/"),
        dict(t="Wasserman — All of Statistics, Ch. 8 (The Bootstrap)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
    ],
    hints=[
        "`bootstrap_samples`: use `rng = np.random.default_rng(seed)` and draw `idx = rng.integers(0, n, size=(n_boot, n))` (resampling WITH replacement of exact size `n`).",
        "`basic_ci` reflects quantiles around `theta_hat`: `(2*theta_hat - q_{1-alpha/2}, 2*theta_hat - q_{alpha/2})`. `studentized_ci` computes `t_b = (theta_b - theta_hat) / se_b` using `n_inner` resamples from each outer resample, then returns `(theta_hat - t_{1-alpha/2}*se_hat, theta_hat - t_{alpha/2}*se_hat)`.",
        "`jackknife_bias_se`: compute `theta_loo[i] = stat_fn(np.delete(x, i))`, `mean_loo = mean(theta_loo)`, `bias = (n - 1) * (mean_loo - theta_hat)`, `corrected = theta_hat - bias`, and `se = sqrt((n - 1) / n * sum((theta_loo - mean_loo)**2))`.",
    ],
    predict=[
        dict(id="norm_cov", q="On right-skewed LogNormal(0, 1) samples of size n=20, what is the empirical coverage of a nominal 95% **normal asymptotic CI** for the mean?", lo=55, hi=98, step=1, start=85, tol=10, unit="%"),
        dict(id="stud_cov", q="And what is the empirical coverage of the **studentized bootstrap-t** 95% CI for the mean on the exact same n=20 samples?", lo=60, hi=99, step=1, start=92, tol=8, unit="%"),
    ],
    knobs=[dict(id="n", label="Sample size n", options=[12, 20, 50], default=20)],
    goal="Studentized bootstrap-t achieves higher coverage than both the normal CI and percentile bootstrap for the skewed mean, and jackknife eliminates the 1/n variance bias.",
    debrief="""
On small, right-skewed samples (`LogNormal(0, 1)`, `n = 20`), the sample mean and sample standard deviation are **strongly positively correlated**: whenever a sample happens to miss the right tail, both `x_bar` and `s` are simultaneously too small, so a symmetric normal CI (`x_bar +/- 1.96 * s / sqrt(n)`) sits too far left *and* too narrow!

- **Percentile bootstrap** captures some skewness, yet still suffers first-order coverage error (~`83%` at `n = 20`).
- **Basic (pivotal) bootstrap** flips the asymmetry the wrong way for a skewed mean, performing worse than percentile.
- **Studentized bootstrap-t** divides by each resample's own `SE*`, forming an asymptotically pivotal `t*` statistic whose left and right tails adjust automatically—lifting coverage close to the nominal `95%` (second-order accurate!).

Meanwhile, the **jackknife** estimates bias by leaving out one observation at a time. For the `1/n` biased sample variance, jackknife bias correction recovers the exact unbiased `1/(n-1)` variance algebraically—to machine precision!

**On real data.** Creatinine in 40 heart-failure patients who died is strongly skewed. The percentile interval for the mean is 1.48 to 2.41, but the studentized one runs from **1.43 to 3.04**, reaching **2.6×** as far above the mean as below. It is the only method here that takes seriously how much a few very sick patients could move the average.
""",
)
