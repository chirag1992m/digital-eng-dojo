META = dict(
    act=3, n=3, year=1995, title="Twenty tests, one false discovery",
    tag="Bonferroni, Holm & Benjamini-Hochberg",
    minutes=15, concepts=["fdr"],
    models="GWAS genomics, A/B metric guardrails, feature screening, and quantitative finance",
    brief="""
Run one hypothesis test at `α = 0.05` and you accept a 5% false-positive risk. Run 20 independent tests on pure noise and your chance of at least one false positive jumps to `1 - 0.95^20 = 64%`. Run 100 tests and it reaches `99.4%`.

The two classic cures target different error rates:

- **Family-Wise Error Rate (FWER)** — probability of *even one* false positive across all `M` tests. Controlled by `bonferroni(pvals, alpha=0.05)` and the strictly more powerful step-down `holm_bonferroni(pvals, alpha=0.05)`.
- **False Discovery Rate (FDR)** — expected *proportion* of false discoveries among the tests you reject. Controlled by the step-up `benjamini_hochberg(pvals, q=0.05)`, which compares sorted p-values against the rising line `(i / M) * q`.

Implement all three procedures in NumPy, returning `(reject_mask, adjusted_values)` in the **original input order**. Then run a 100-hypothesis screening study to compare False Discovery Proportion, FWER, and detection power across all four regimes.
""",
    refs=[],
    reads=[
        dict(t="Benjamini & Hochberg (1995): Controlling the False Discovery Rate (JRSS-B)", u="https://www.jstor.org/stable/2346101"),
        dict(t="Efron & Hastie: Computer Age Statistical Inference (Ch. 15: Large-Scale Testing & FDR)", u="https://hastie.su.domains/CASI/"),
        dict(t="Wasserman, All of Statistics (Ch. 10: Hypothesis Testing)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
    ],
    hints=[
        "Bonferroni simply scales `adj = np.minimum(1.0, p * m)` and rejects where `adj <= alpha`.",
        "Holm-Bonferroni sorts `p` ascending, multiplies rank `i` (0-indexed) by `(m - i)`, enforces step-down monotonicity with `np.maximum.accumulate`, caps at `1.0`, and scatters back via `adj[order] = adj_sorted`.",
        "Benjamini-Hochberg multiplies sorted `p_(i)` by `m / i` (1-indexed), enforces step-up monotonicity from the right with `np.minimum.accumulate(raw[::-1])[::-1]`, caps at `1.0`, and restores the original index order.",
    ],
    predict=[
        dict(
            id="uncorr_fwer",
            q="When screening `M = 100` hypotheses (`85` true nulls, `15` real signals) at uncorrected `p < 0.05`, in what percentage of trials do you get **at least one** false discovery (FWER)?",
            lo=0, hi=100, step=2, start=50, tol=15, unit="%",
        ),
        dict(
            id="bh_power",
            q="What percentage of the `15` real signals does **Benjamini-Hochberg** (`q = 0.05`) recover (compared with ~35% under Bonferroni)?",
            lo=10, hi=100, step=2, start=45, tol=18, unit="%",
        ),
    ],
    knobs=[
        dict(id="n_signals", label="Real signals out of M = 100", options=[0, 15, 40], default=15),
    ],
    goal="Benjamini-Hochberg holds empirical FDR ≤ 7.5% while beating Bonferroni's power by at least 15 percentage points (when n_signals > 0), and Holm/Bonferroni hold FWER ≤ 10%.",
    debrief="""
**FWER and FDR answer fundamentally different questions.**

Without correction on 100 tests (`85` nulls), virtually every run (~99%) contains false positives, and roughly a quarter of all "discoveries" are illusions.

Bonferroni and Holm slam the door shut on FWER—holding the chance of *any* false positive below 5%—but they pay a steep price in power, missing nearly two-thirds of real effects. Holm-Bonferroni uniformly dominates Bonferroni at zero cost (same FWER guarantee, strictly smaller denominators after rank 1), yet both stay conservative when many tests are real.

Benjamini-Hochberg changes the contract: instead of promising *zero* false alarms, it promises that on average at most `q = 5%` of your flagged discoveries are false (`E[V / max(R, 1)] ≤ q · M0 / M`). Because the acceptance line `(i / M) · q` rises with every additional real signal, BH adapts to the signal density—nearly **doubling** discovery power over Bonferroni at `15` signals, and pulling even further ahead at `40` signals—while still collapsing cleanly to FWER ≤ 5% when `n_signals = 0`!

**On real data.** Testing 22 real voice features for a link with Parkinson's, on one average per speaker, **18** pass at p < 0.05. Benjamini-Hochberg keeps **16**; Holm and Bonferroni keep only **3**. The gap is large because many of the features are near-copies of each other (several are versions of jitter and shimmer), so most of the 16 are not separate findings.
""",
)
