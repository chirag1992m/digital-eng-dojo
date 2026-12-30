META = dict(
    act=3, n=6, kind="incident", run_any=True, year=2021,
    title="The A/B test that shipped a 0% win",
    tag="Debug an A/B experimentation platform",
    minutes=20, concepts=["debugging"], models="",
    brief="""
**What we know.** Product teams started celebrating an unusual surge of "statistically significant" A/B test wins—yet quarter-end holdout metrics barely budged. We ran a battery of pure A/A tests (identical control and treatment, **0% true lift**) through the experimentation platform's decision engine. Nothing crashed, no NaNs appeared, and every p-value sat neatly in `[0, 1]`. Yet the platform shipped more than **20%** of those zero-lift A/A tests as winners!

Run the diagnostic experiment first (tab 2) and inspect all three panels. Commit to your root-cause diagnosis, then fix **all three silent bugs** in the platform code and make every unit test pass.

One bug drives the >20% A/A false-ship catastrophe. The other two silently poison lift estimates and wave corrupted SRM splits right through to production.
""",
    refs=[],
    reads=[
        dict(t="Kohavi, Deng, Frasca, Walker, Xu & Pohlmann (2013): Online Controlled Experiments at Large Scale (KDD)", u="https://dl.acm.org/doi/10.1145/2487575.2488217"),
        dict(t="Johari et al. (2017): Peeking at A/B Tests (KDD)", u="https://dl.acm.org/doi/10.1145/3097983.3097992"),
        dict(t="Fabijan et al. (2019): Diagnosing Sample Ratio Mismatch (KDD)", u="https://dl.acm.org/doi/10.1145/3292500.3330722"),
    ],
    hints=[
        "Look at `run_sequential_decision`: it checks the experiment every day and stops as soon as a fixed-horizon z-test crosses `0.05`. Replace the daily decision rule with the always-valid mSPRT running p-value `exp(-max_{t<=d} max(0, log_lam_t))`.",
        "Look at `compute_cuped_lift`: it fits separate `theta_ctrl` and `theta_trt` per arm and subtracts `theta * x` without centering `x`! When `mean(X) = 50`, tiny differences between `theta_ctrl` and `theta_trt` inject massive `-(theta_trt - theta_ctrl) * 50` phantom lifts. Pool both arms to estimate ONE `theta` and center by ONE pooled `mean(X)`.",
        "Look at `validate_experiment_health`: a flat `10%` imbalance threshold ignores sample size completely—letting a `10,500 vs 9,500` split (`p = 1.5e-12`) pass as healthy. Use a Pearson chi-square SRM test (`chi2_sf(stat, 1) >= alpha`).",
    ],
    predict=[
        dict(
            id="cause",
            q="Which bug causes the platform to ship >20% of zero-lift A/A tests as winners?",
            options=[
                "The random number generator reuses the same seed across arms",
                "Daily peeking with fixed-horizon p-values inflates false positives",
                "The sample size per day is too small for the Central Limit Theorem",
                "The significance threshold alpha is set to 0.25 instead of 0.05",
            ],
        ),
    ],
    knobs=[
        dict(id="days", label="Experiment duration (daily looks)", options=[7, 14, 28], default=14),
    ],
    debrief="""
**Three silent statistical bugs—zero exceptions, completely broken decisions.**

1. **Bug 1 (the headline failure): Daily peeking with fixed-horizon `p < 0.05`.** Checking a standard z-test every day for 14 days turns a 5% test into a ~22% false-positive machine—and notice how changing the `days` knob from `7` to `28` climbs the false-ship rate even higher. Switching to an always-valid mSPRT martingale p-value keeps the A/A false-ship rate safely under `5%` regardless of how many days you peek.
2. **Bug 2: Unpooled, uncentered CUPED adjustment.** Fitting separate slopes `theta_ctrl` and `theta_trt` and computing `y - theta_arm * x` without subtracting the pooled covariate mean injects a spurious shift `-(theta_trt - theta_ctrl) * mean(X)`. When `mean(X) = 50`, random slope jitter explodes the A/A lift RMSE by ~4–5×! Pooling `theta` and centering by pooled `mean(X)` restores strict shift-invariance and unbiased variance reduction.
3. **Bug 3: Heuristic 10% SRM rule instead of a `χ²` test.** A 52.5% / 47.5% split is harmless random noise at `N = 100` (`p = 0.62`), but a catastrophic telemetry failure at `N = 20,000` (`χ² = 50`, `p = 1.5e-12`). A fixed percentage threshold cannot tell the two apart; Pearson's chi-square test catches the real outage immediately.

**On real data.** The same bugs on real outcomes with no true effect. Splitting real bank calls at random and peeking for 14 days, the broken code ships **16%** of A/A tests against **1%** when fixed. On real school grades, the broken CUPED formula is off by a typical **1.2 grade points**, when the fixed one is off by **0.15**.
""",
)
