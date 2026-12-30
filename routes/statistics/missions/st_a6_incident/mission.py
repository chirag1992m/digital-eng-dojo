META = dict(
    act=1, n=6, kind="incident", run_any=True, year=2018, title="The impossible conversion rate", tag="Debug a probability & telemetry pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** After a telemetry pipeline refactor, the executive dashboard started reporting numbers that sound too good to be true:

- The fraud classifier claims **95.0% alert precision** even though true fraud is only **1%** of traffic — and changing the base rate barely moves the reported precision at all.
- Checkout conversion jumped to **12.2%** overnight, even though the two largest traffic channels (99% of all visits) convert below **1.6%**.
- Latency variance on Unix-millisecond timestamps occasionally turns negative or spikes by orders of magnitude.

Nothing crashes and every number is finite. Run the experiment first to compare **this code** against the healthy reference pipeline, commit your diagnosis, then fix all **three silent statistical bugs** and make the tests pass.
""",
    refs=[],
    reads=[
        dict(t="Seeing Theory — Conditional Probability & Base Rate Fallacy", u="https://seeing-theory.brown.edu/compound-probability/index.html"),
        dict(t="Goldberg (1991) — What Every Computer Scientist Should Know About Floating-Point Arithmetic", u="https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html"),
        dict(t="Simpson's Paradox & Aggregation Bias (Wikipedia)", u="https://en.wikipedia.org/wiki/Simpson%27s_paradox"),
    ],
    hints=[
        "Look at `estimate_ppv`: in `false_pos = prior * (1.0 - specificity)`, `prior` cancels out of `true_pos / (true_pos + false_pos)`! Who produces false positives: positive cases (`prior`) or negative cases (`1 - prior`)?",
        "Look at `streaming_variance`: subtracting `sum(x^2)` and `sum(x)^2 / n` destroys precision when `x` sits near `1e8` or `1e9`. Use Welford's online recurrence or center by the mean first.",
        "Look at `overall_conversion_rate`: averaging per-segment ratios `mean(conversions / visits)` treats a 500-visit promo segment equally with a 100,000-visit organic channel. Sum numerators and denominators separately.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does the fraud alert dashboard report ~95% precision regardless of the true fraud base rate?",
            options=[
                "estimate_ppv weights false positives by prior instead of (1 - prior), ignoring the base rate",
                "estimate_ppv swaps sensitivity and specificity in the numerator",
                "The fraud detector's sensitivity degrades when the base rate drops",
                "The variance estimator divides by n instead of n - 1",
            ],
        )
    ],
    knobs=[dict(id="base_rate", label="True fraud base rate", options=[0.002, 0.01, 0.05], default=0.01)],
    debrief="""
Three silent statistical bugs — none raises an exception, and every single one passes casual inspection:

**1. Base-rate cancellation in `estimate_ppv`.** Writing `false_pos = prior * (1 - specificity)` instead of `(1 - prior) * (1 - specificity)` lets `prior` cancel cleanly out of the fraction, freezing reported precision at `0.95 / (0.95 + 0.05) = 95.0%` at every base rate. At a true 1% fraud rate, 99% of events are legitimate, so true PPV is only **16.1%** — nearly 5 in 6 alerts are false alarms.

**2. Catastrophic cancellation in `streaming_variance`.** Computing `(sum(x^2) - sum(x)^2 / n) / (n - 1)` on values offset by `1e9` subtracts two `~1e21` floats whose precision gap exceeds the variance itself. Replacing it with Welford's recurrence recovers full precision in one pass.

**3. Unweighted average of ratios in `overall_conversion_rate`.** `np.mean(conversions / visits)` gives two tiny promo segments (1,500 visits total, 18–28% conversion) the same weight as 150,000 core visits (1.2–1.6% conversion), inflating overall conversion from **1.53%** to **12.20%**. Always take the ratio of sums (`sum(conversions) / sum(visits)`), never the average of ratios.

**On real data.** Real text messages make the first bug checkable, because P(spam | word) can simply be counted. For messages containing "call", the broken code claims **91%** are spam. The count says **60%**, and the fixed formula agrees exactly. The averaging bug is just as large: over 45,211 bank sales calls, averaging the 12 monthly rates reports **23.5%** conversion when the truth is **11.7%**, since the best months had few calls.
""",
)
