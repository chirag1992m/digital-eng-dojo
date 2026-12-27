META = dict(
    act=6, n=6, kind="incident", run_any=True, year=2023,
    title="The forecaster with R² = 0.96 that lost money",
    tag="Debug a time-series & bandit pipeline",
    minutes=20, concepts=["debugging"], models="",
    brief="""
**What we know.** The quant team shipped a three-stage sequential pipeline: an AR(p) forecaster, a cross-series feature correlation filter, and a UCB bandit router.

Offline backtests looked extraordinary—`R² ≈ 0.95` and dozens of "strongly correlated" macro features (`|r| > 0.7`). The week it went live, forecast `R²` plunged below `0.45`, the feature screen kept pulling in pure noise, and the bandit router stopped trying the winning strategy altogether. Nothing crashed and every number is finite.

Run the experiment first and inspect the three diagnostics. Then commit your diagnosis below, fix all **three silent bugs**, and make every test pass.
""",
    refs=[],
    reads=[
        dict(t="Hyndman & Athanasopoulos — Time series cross-validation (FPP3 Ch. 5.10)", u="https://otexts.com/fpp3/tscv.html"),
        dict(t="Granger & Newbold (1974) — Spurious Regressions in Econometrics", u="https://doi.org/10.1016/0304-4076(74)90034-7"),
        dict(t="Lattimore & Szepesvári — Bandit Algorithms (Ch. 7: UCB)", u="https://tor-lattimore.com/downloads/book/book.pdf"),
    ],
    hints=[
        "Look at how `evaluate_ar_forecaster` splits `(X, y)` into train and test. If row `t` is in test while `t − 1` and `t + 1` sit in train, what happens to reported `R²` on a persistent series?",
        "In `check_series_correlation(x, y)`, two independent random walks wander together in raw levels. What simple transform makes them stationary before computing Pearson correlation?",
        "Check the denominator inside `np.sqrt(...)` in `ucb_select_arm`. If every arm receives the exact same bonus `c * sqrt(ln(t) / t)`, does the exploration bonus ever change `argmax`?",
    ],
    predict=[dict(
        id="cause",
        q="Which bug inflates the offline forecaster's reported R² to ~0.95 while live walk-forward R² is much lower?",
        options=[
            "The AR lag matrix is built in reverse chronological order",
            "Random 80/20 shuffling leaks adjacent future timestamps into training",
            "The intercept term is dropped during OLS estimation",
            "First-differencing removes the true autoregressive signal",
        ],
    )],
    knobs=[dict(id="ar_phi", label="Series persistence φ", options=[0.5, 0.85, 0.97], default=0.97)],
    debrief="""
**1. Random 80/20 shuffling breaks time-series validation.** Shuffling lag rows puts adjacent timestamps (`t − 1` and `t + 1`) into the training set and stretches the test set across the full multi-year excursion. On a persistent series (`φ = 0.97`), that inflates `SS_tot` and leaks the future regime level—turning a modest chronological `R² ≈ 0.35–0.45` into an illusory `R² ≈ 0.95`. Lower the `ar_phi` knob to `0.5` and watch the illusion shrink on fast-mixing stationary data.

**2. Correlating raw non-stationary levels manufactures fake signals.** Independent random walks regularly produce `|r| > 0.7` in levels. Taking first differences (`np.diff(x), np.diff(y)`) drops spurious correlations near zero (`|r| ≈ 0.06`) while still faithfully recovering true co-movements in returns!

**3. Dividing UCB's exploration bonus by total `t` instead of per-arm `counts` turns UCB into pure greedy.** When every arm gets the exact same constant bonus `c √(ln(t) / t)`, adding a constant to every entry of `means` never changes `argmax`. Any arm that happens to return `0` on its first pull is abandoned forever, replacing `O(log T)` regret with runaway linear regret.

**On real data.** Monthly CO2 at Mauna Loa and US industrial production correlate at **0.95** over 1959 to 2024, simply because both grew. Their month-to-month changes correlate at **−0.04**. The shuffling bug is quieter here: on US unemployment the leaky split reports R² = **0.990** and the honest one **0.994**. Leakage does not always inflate the score, so a sensible-looking number does not prove your split is sound.
""",
)
