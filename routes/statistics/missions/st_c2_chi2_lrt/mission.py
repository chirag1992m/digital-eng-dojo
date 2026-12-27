META = dict(
    act=3, n=2, year=1900, title="Goodness of fit & Sample Ratio Mismatch",
    tag="Chi-square, G-test & SRM checks",
    minutes=15, concepts=["chi2_srm"],
    models="Microsoft ExP, Booking.com, LinkedIn, Netflix, and Optimizely telemetry guardrails",
    brief="""
Before trusting any A/B test metric, check whether the traffic split actually matched the design. If a 50/50 test records 100,000 users in Control and 98,000 in Treatment, that looks like "just 1% off"—yet `chi2 = 20.2`, `p = 7e-6`. That is a **Sample Ratio Mismatch (SRM)**: a broken redirect, bot filter, or dropped beacon that almost always removes a *non-random* slice of users and invents completely fake conversion lifts.

Implement four categorical goodness-of-fit and SRM tools in pure NumPy:

- `chi2_gof(observed, expected)` — Pearson's `sum((O - E)^2 / E)`, returning `(stat, df, p_value)`.
- `g_test_gof(observed, expected)` — Wilks's likelihood-ratio G-test `2 * sum(O * log(O / E))`, returning `(stat, df, p_value)`.
- `chi2_independence(table)` — 2D contingency-table test comparing observed cells against `row_sum * col_sum / total`.
- `check_srm(counts, target_ratios, alpha=0.001)` — normalizes `target_ratios`, runs `chi2_gof`, and returns `(is_srm, p_value, chi2_stat)`.

In the experiment, you will inject a tiny asymmetric telemetry drop (2% of non-converting sessions) into an A/A test with **zero true lift**, measure SRM detection power across `N = 1k..200k`, and watch naive conversion tests falsely declare a winner.
""",
    refs=[],
    reads=[
        dict(t="Kohavi, Tang & Xu: Trustworthy Online Controlled Experiments (Ch. 21: SRM)", u="https://experimentguide.com/"),
        dict(t="Fabijan et al. (2019): Diagnosing Sample Ratio Mismatch in Online Controlled Experiments (KDD)", u="https://dl.acm.org/doi/10.1145/3292500.3330722"),
        dict(t="Lukas Vermeer: Sample Ratio Mismatch (SRM) resources & checker", u="https://www.lukasvermeer.nl/srm/"),
    ],
    hints=[
        "Pearson's chi-square is `sum((obs - exp)**2 / exp)` with `df = len(obs) - 1`, and its right-tail p-value is `chi2_sf(stat, df)`.",
        "In `g_test_gof`, filter to `obs > 0` before computing `2 * sum(obs * log(obs / exp))` so zero cells contribute `0` instead of `NaN`.",
        "In `chi2_independence`, outer-multiply row totals and column totals and divide by `total`, with `df = (R - 1) * (C - 1)`. In `check_srm`, normalize `ratios = ratios / sum(ratios)` so `[50, 50]` and `[0.5, 0.5]` both work.",
    ],
    predict=[
        dict(
            id="srm_power",
            q="At `N = 200,000` users and a **2% asymmetric logging drop** on Treatment, what percentage of runs trigger the `alpha = 0.001` SRM alarm?",
            lo=0, hi=100, step=2, start=50, tol=20, unit="%",
        ),
        dict(
            id="fake_win",
            q="With **zero true treatment effect**, if that 2% drop silently loses non-converting bounced sessions at `N = 200,000`, what percentage of runs falsely show a significant (`p < 0.05`) conversion lift?",
            lo=0, hi=100, step=2, start=20, tol=22, unit="%",
        ),
    ],
    knobs=[
        dict(id="drop_rate", label="Asymmetric treatment drop rate", options=[0.0, 0.02, 0.05], default=0.02),
    ],
    goal="At 2% asymmetric drop and N = 200k, SRM catches >75% of corrupted runs while unguarded conversion tests falsely ship >65% of A/A runs (or <8% false alarms when drop_rate = 0).",
    debrief="""
**An SRM is a stop-the-line data-quality failure, never a minor cosmetic imbalance.**

Even a 2% drop on one arm looks tiny in a dashboard table (`50.5%` vs `49.5%`), which is why human eyes miss it—and why small tests (`N ≤ 10k`) lack the power to detect it. Once traffic reaches `N = 200k`, Pearson's chi-square (and Wilks's G-test, which agrees closely for large counts) catches nearly 90% of runs even at the strict `alpha = 0.001` threshold.

Why does a 2% logging drop wreck the experiment? Because telemetry loss is almost never uniform across users: slow mobile devices, ad blockers, redirects, and quick bouncers disappear first—and those users convert at a much lower rate than engaged users. Removing 2% of non-converters from Treatment mathematically inflates Treatment's observed conversion rate by `1 / 0.98 = +2.04%` relative, causing **over 80% of pure A/A runs** at `N = 200k` to report a fake statistically significant win.

Always run `check_srm(..., alpha=0.001)` automatically before reading a single metric.

**On real data.** Do earthquakes prefer a weekday? For 1,780 quakes in 2023 the test says no (**p = 0.50**), as it should. For Berkeley's 1973 graduate admissions, admission and sex are clearly related overall (χ² = **92**), yet tested department by department, only **1 of 6** is significant. The pooled test is not wrong. It answers a different question, because men and women applied to different departments.
""",
)
