META = dict(
    act=2, n=6, kind="incident", run_any=True, year=2019, title="The confidence interval that covered 61%", tag="Debug a resampling & CI pipeline",
    minutes=20, concepts=["debugging"], models="",
    brief="""
**What we know.** An analytics team shipped a resampling & confidence-interval library to evaluate session-level user metrics. Every CI says "95%", nothing throws an exception, and every interval brackets the sample mean—yet backtests show the true population mean falls inside the interval only **~61% of the time**.

Run the experiment first and read the diagnostics. Then diagnose the primary failure mode below, fix all **three** silent bugs in the file, and make every test pass.

One bug destroys coverage on clustered user data. Two more silent bugs sit right beside it in the helper utilities.
""",
    refs=[],
    reads=[
        dict(t="Cameron, Gelbach & Miller (2008) Bootstrap-Based Improvements for Inference with Clustered Errors", u="https://direct.mit.edu/rest/article-abstract/90/3/414/57731/Bootstrap-Based-Improvements-for-Inference-with"),
        dict(t="Deng, Lu & Litz (2017) Trustworthy Analysis of Online A/B Tests: Pitfalls, Challenges and Solutions", u="https://dl.acm.org/doi/10.1145/3018661.3018677"),
        dict(t="Efron & Tibshirani — An Introduction to the Bootstrap", u="https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317"),
    ],
    hints=[
        "Look at `cluster_bootstrap_ci`: is `cluster_ids` actually used? Resampling rows i.i.d. treats 10 correlated sessions from the same user as 10 independent users, deflating SE by `sqrt(1 + (m - 1) * ICC)`.",
        "Look at `bootstrap_mean_se`: what happens when you draw `len(x)` items with `replace=False`? Every resample is just a permutation of `x`, so every bootstrap mean is identical!",
        "Look at `small_sample_ci`: two subtle slips for small `n = 8`—biased `ddof=0` underestimates sample variance, and hardcoded normal `1.96` ignores `alpha` and the heavy tails of the Student `t_{n-1}` distribution (`t_ppf` is available in `stat_lab.math_utils`).",
    ],
    predict=[
        dict(
            id="cause",
            q="Why did the 95% confidence interval on clustered user metrics only cover the true mean ~61% of the time?",
            options=[
                "Individual observations were resampled i.i.d. instead of resampling whole clusters",
                "The bootstrap drew too few resamples (n_boot = 300 is too small)",
                "The percentile interval endpoints were swapped (97.5% and 2.5%)",
                "The cluster means were weighted by cluster size instead of equally",
            ],
        )
    ],
    knobs=[dict(id="obs_per_cluster", label="Repeated rows per cluster", options=[4, 10, 20], default=10)],
    debrief="""
**1. Row-level resampling on clustered data (the headline bug).** When each user generates `m = 10` correlated events, effective sample size is governed by the number of *users*, not the number of *rows*. Resampling rows i.i.d. ignores the intra-cluster correlation (`ICC ~ 0.48`), underestimating the standard error by the design effect `sqrt(1 + (m - 1) * ICC) ~ 2.3x`—so nominal 95% CIs cover only **~61%** of the time! Try increasing the knob to `20` rows/cluster: coverage collapses even further to **~47%**, while true cluster resampling stays right near `94%`.

**2. Resampling without replacement (`replace=False`).** Drawing `n` items from `n` without replacement merely shuffles `x`. Every replicate has the exact same mean, collapsing the bootstrap SE to `0.0`!

**3. Small-sample normal CI with `ddof=0`.** At `n = 8`, dividing variance by `n` instead of `n - 1` shrinks the estimated SE by `sqrt(7/8)`, and using `z = 1.96` instead of `t_{0.975, 7} = 2.365` shaves another `17%` off the interval width—dropping true coverage from `95%` down to `~88%`.

**On real data.** The same bug on real data: 195 voice recordings sound like a decent sample, but they come from only **32 speakers**. Resampling recordings gives an interval for mean voice clarity that is **1.2 dB** wide. Resampling speakers gives **3.0 dB**, **2.5×** as wide. The honest sample size is much closer to 32 than to 195.
""",
)
