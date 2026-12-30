META = dict(
    act=1, n=2, year=1962, title="Tails break the average", tag="Welford streaming & robust location",
    minutes=15, concepts=["moments"], models="",
    brief="""
Two silent hazards corrupt summary statistics in real systems:

1. **Floating-point cancellation.** The textbook one-pass formula $\\frac{1}{n-1}(\\sum x_i^2 - n\\bar{x}^2)$ subtracts two nearly equal huge numbers whenever data sits on a large offset (Unix timestamps, financial ledgers). Variance turns noisy or even negative.
2. **Heavy tails and outliers.** A single corrupted latency spike can drag the sample mean arbitrarily far from the center.

Build **Welford/Pébay's** single-pass streaming moments (`WelfordStats` for mean, variance, skewness, excess kurtosis), plus two robust location estimators: `trimmed_mean` and `median_of_means` (the sub-Gaussian estimator of Lugosi & Mendelson).
""",
    refs=[],
    reads=[
        dict(t="Wasserman — All of Statistics, Ch. 3 (Expectation & Moments)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Welford (1962) / Knuth TAOCP Vol. 2 — Accurately Computing Running Variance", u="https://www.johndcook.com/blog/standard_deviation/"),
        dict(t="Lugosi & Mendelson (2019) — Mean Estimation and Regression Under Heavy-Tailed Distributions", u="https://arxiv.org/abs/1906.04280"),
    ],
    hints=[
        "`WelfordStats.update(x)`: let `n1 = self.n; self.n += 1; delta = x - self.mean; delta_n = delta / self.n; delta_n2 = delta_n * delta_n; term1 = delta * delta_n * n1`. Update `m4` first, then `m3`, then `m2`, and `mean += delta_n`.",
        "Moment ratios: `variance(ddof=1) = m2 / (n - ddof)`, `skewness = sqrt(n) * m3 / m2**1.5`, excess `kurtosis = n * m4 / m2**2 - 3`.",
        "`trimmed_mean`: sort `x`, drop `k = int(proportion * len(x))` smallest and `k` largest values, average the rest. `median_of_means`: split `x` into `num_blocks` chunks with `np.array_split`, take each block mean, return `np.median`.",
    ],
    predict=[
        dict(id="mean_rmse", q="Take `n = 150` latency draws from `N(50, 5²)` with **2% gross outliers** from `N(50, 1000²)`. What is the RMSE of the ordinary **sample mean**?", lo=0.0, hi=25.0, step=0.2, start=3.0, tol=4.0, unit="ms"),
        dict(id="mom_rmse", q="On the exact same 2%-contaminated streams, what is the RMSE of **median-of-means** (`11` blocks)?", lo=0.0, hi=10.0, step=0.1, start=4.0, tol=1.5, unit="ms"),
    ],
    knobs=[dict(id="contamination", label="Outlier contamination rate", options=[0.0, 0.02, 0.05], default=0.02)],
    goal="Welford stays within 1e-6 of true variance on 1e9-shifted data while naive fails by > 1.0, and robust estimators slash contaminated RMSE by > 10×.",
    debrief="""
On `1e9 + N(0, 1)`, squaring each number lands near `1e18` — right at the edge of IEEE-754 float64's 53-bit significand (`ULP ≈ 128`). Subtracting `sum(x²)` and `n * mean²` wipes out all significant digits of the variance, returning garbage or even negative numbers. Welford's recurrence always works with small deviations `delta = x - mean`, keeping full precision in a single streaming pass.

Under **2% contamination**, the ordinary sample mean has a **breakdown point of 0%**: just 3 outliers in 150 draws blow its RMSE up to **~11.5 ms** (nearly 30× worse than the clean standard error `5 / √150 ≈ 0.41 ms`).

Both **10% trimmed mean** and **median-of-means (11 blocks)** isolate the outliers and hold RMSE near **0.45–0.65 ms**. Try increasing the contamination knob to **5%** (~7.5 outliers per 150 draws): once outliers touch more than half of the 11 blocks, median-of-means begins to break down (showing why `num_blocks` must exceed twice the outlier count), whereas 10% trimming still discards 15 values per tail.

**On real data.** The 1,780 magnitude 5+ earthquakes of 2023 are far wilder than any contamination knob. The two strongest released **28%** of all the energy, excess kurtosis is over **400**, and the running mean never settles: it starts high after the February earthquakes in Turkey and drifts down for the rest of the year. The median quake has under 4% of the mean energy. Robust estimates are steadier, but notice what they answer: if you want the *total* energy, the outliers are the signal, and trimming them away is wrong.
""",
)
