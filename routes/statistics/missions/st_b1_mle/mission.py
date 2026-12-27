META = dict(
    act=2, n=1, year=1922, title="Maximum likelihood & Fisher information", tag="MLE, Newton-Raphson & Cramér-Rao",
    minutes=20, concepts=["mle"], models="",
    brief="""
Maximum likelihood picks the parameters that make the observed data most probable—and its curvature at the peak tells you how uncertain that estimate is.

For a **Poisson** count model, the MLE has a clean closed form (`mean(x)`), and the observed Fisher information `-l''(lam)` gives the Wald standard error directly.

For a **Gamma** distribution with shape `k` and scale `theta`, profiling out `theta = mean(x) / k` leaves a nonlinear score equation in `k`: `log(k) - digamma(k) = log(mean(x)) - mean(log(x))`. Solve it with **Newton-Raphson** using the provided pure-Python `digamma` and `trigamma` functions, then compute the exact `2x2` Fisher information matrix and invert it in `cramer_rao_se`.
""",
    refs=[],
    reads=[
        dict(t="Fisher (1922) On the Mathematical Foundations of Theoretical Statistics", u="https://royalsocietypublishing.org/doi/10.1098/rsta.1922.0009"),
        dict(t="Wasserman — All of Statistics, Ch. 9 (Parametric Inference)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Casella & Berger — Statistical Inference, Ch. 7 (Point Estimation & CRLB)", u="https://online.stat.psu.edu/stat415/lesson/1/1.2"),
    ],
    hints=[
        "For `poisson_mle(x)`: `lam = mean(x)`, `log_lik = sum(x * log(lam) - lam - lgamma(x + 1))`, observed Fisher information `I(lam) = sum(x) / lam**2 = n / lam`, and `se = 1 / sqrt(I(lam))`.",
        "For `gamma_mle(x)`: set `s = log(mean(x)) - mean(log(x))`. Start at `k = (3 - s + sqrt((s - 3)**2 + 24*s)) / (12*s)` and iterate `g = log(k) - digamma(k) - s`, `gp = 1/k - trigamma(k)`, `k = k - g / gp` until `abs(g / gp) < tol`.",
        "For Gamma(k, theta) at the MLE `theta = mean(x) / k`, the `2x2` Fisher information matrix is `n * [[trigamma(k), 1/theta], [1/theta, k / theta**2]]`. `cramer_rao_se` takes `1 / sqrt(F)` for a scalar or `sqrt(diag(inv(F)))` for a matrix.",
    ],
    predict=[
        dict(id="mle_eff", q="On skewed Gamma(k=1.5, theta=2.0) samples of size n=300, what is the **relative efficiency** (`CRLB / empirical variance`) of the Gamma **MLE** for shape `k`?", lo=30, hi=120, step=1, start=80, tol=18, unit="%"),
        dict(id="mom_eff", q="And what is the relative efficiency (`CRLB / empirical variance`) of **Method of Moments** (`mean^2 / var`) on the same n=300 Gamma samples?", lo=20, hi=110, step=1, start=75, tol=16, unit="%"),
    ],
    knobs=[dict(id="shape", label="True Gamma shape k", options=[0.8, 1.5, 4.0], default=1.5)],
    goal="Gamma MLE achieves at least 80% efficiency relative to the Cramér-Rao lower bound at n=300 and cuts variance by at least 30% vs Method of Moments.",
    debrief="""
The Cramér-Rao lower bound sets the speed limit for unbiased estimation: no regular estimator can beat `1 / I_n` asymptotically.

**Why Gamma MLE crushes Method of Moments.** Method of Moments only uses the first two sample moments (`mean` and `var`). On a skewed Gamma distribution (`k = 1.5`), heavy right-tail draws make the sample variance noisy, wasting roughly **half** of your data—its relative efficiency sits near `50%` (you would need twice as many samples to match MLE precision). By using `mean(log(x))`, the sufficient statistic for `k`, MLE achieves the Cramér-Rao lower bound (~`100%` efficiency).

Try the **shape knob**: as `k` drops to `0.8` (more skewed), Method of Moments loses even more efficiency (~`30%`); as `k` rises to `4.0` (closer to Gaussian, where mean and variance *are* sufficient), MoM catches up toward ~`75%`.

**On real data.** Magnitude 5+ earthquakes in 2023 arrived at a fitted rate of **4.9 a day**, but a Poisson process is the wrong model: the variance of the daily counts is **4.5×** the mean, and one day in December had 62. The Gamma fit to waiting times between magnitude 6+ quakes says the same thing, with shape **0.69 ± 0.07** where memoryless waiting would give 1. Aftershocks cluster. Maximum likelihood always returns an answer, so checking the model is still your job.
""",
)
