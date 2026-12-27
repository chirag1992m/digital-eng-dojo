META = dict(
    act=2, n=4, year=2005, title="Are your probabilities honest?", tag="ECE, Brier, Platt & Isotonic PAVA",
    minutes=20, concepts=["calibration"], models="",
    brief="""
A classifier can achieve **~0.91 ROC-AUC** and still lie egregiously about its confidence. When Gaussian Naive Bayes sees 6 correlated features, it double-counts the same evidence 6 times—pushing predictions toward `0.001` or `0.999` even though it is often wrong.

**ROC-AUC only checks ranking.** **Calibration** checks whether events predicted at probability `p` actually happen a fraction `p` of the time.

Implement four probability-calibration primitives in pure NumPy:

1. `expected_calibration_error(y_true, probs, n_bins=10)` — weighted average $\\sum_m \\frac{|B_m|}{n} |\\text{acc}(B_m) - \\text{conf}(B_m)|$ plus per-bin accuracies and confidences.
2. `brier_decomposition(y_true, probs, n_bins=10)` — Murphy's decomposition verifying $\\text{Brier} \\approx \\text{Reliability} - \\text{Resolution} + \\text{Uncertainty}$.
3. `platt_scaling_fit(scores, y_true)` — 2-parameter sigmoid $\\sigma(a s + b)$ fitted via Newton-Raphson on a held-out calibration split.
4. `isotonic_pava(x, y)` — exact **Pool Adjacent Violators Algorithm (PAVA)** in an $O(n)$ stack pass producing monotonically non-decreasing calibrated probabilities.
""",
    refs=[],
    reads=[
        dict(t="Niculescu-Mizil & Caruana (2005) — Predicting Good Probabilities with Supervised Learning", u="https://dl.acm.org/doi/10.1145/1102351.1102430"),
        dict(t="Guo, Pleiss, Sun & Weinberger (2017) — On Calibration of Modern Neural Networks", u="https://arxiv.org/abs/1706.04599"),
        dict(t="Kevin Murphy — Probabilistic Machine Learning: An Introduction, Ch. 14", u="https://probml.github.io/pml-book/book1.html"),
        dict(t="scikit-learn User Guide — Probability Calibration", u="https://scikit-learn.org/stable/modules/calibration.html"),
    ],
    hints=[
        "`expected_calibration_error`: assign each probability to bin `np.minimum(n_bins - 1, np.floor(np.clip(p, 0, 1) * n_bins).astype(np.int64))` so `p = 1.0` lands in the last bin. Compute bin mean accuracy and mean confidence (`np.nan` for empty bins) and accumulate `(n_m / n) * abs(acc - conf)`.",
        "`brier_decomposition`: compute `brier = mean((p - y)**2)`, `o_bar = mean(y)`, `uncertainty = o_bar * (1 - o_bar)`, `reliability = sum((n_m/n) * (conf_m - acc_m)**2)`, and `resolution = sum((n_m/n) * (acc_m - o_bar)**2)`.",
        "`isotonic_pava`: sort by `x`, group consecutive equal `x` values into initial blocks `[sum_y, count]`, then push each block onto a stack—while the stack has ≥2 blocks and `prev_mean > cur_mean`, pop and merge `[s1+s2, c1+c2]`. Expand block means back into `y_iso`.",
    ],
    predict=[
        dict(id="raw_ece", q="Gaussian Naive Bayes on 6 correlated features achieves **~0.91 ROC-AUC**, yet its probabilities are heavily overconfident. What is its uncalibrated **ECE**?", lo=0.0, hi=0.35, step=0.01, start=0.04, tol=0.05, unit=""),
        dict(id="platt_ece", q="After fitting **Platt Scaling** on 400 held-out calibration points (leaving ROC-AUC unchanged), what does test **ECE** drop to?", lo=0.0, hi=0.25, step=0.005, start=0.10, tol=0.03, unit=""),
    ],
    knobs=[dict(id="cal_size", label="Held-out calibration split size", options=[100, 400, 1500], default=400)],
    goal="Platt Scaling leaves ROC-AUC unchanged while cutting ECE by >65%, reducing Brier Reliability by >70%, and improving overall Brier score; Isotonic PAVA also cuts ECE by >55%.",
    debrief="""
**1. High ROC-AUC does NOT mean honest probabilities.** Because Naive Bayes multiplies 6 correlated feature likelihoods as if they were independent, it exaggerates true log-odds by ~4.5x. Its ranking stays crisp (**~0.91 ROC-AUC**), yet predictions pile up near `0.00` and `1.00`, creating a classic **S-shaped reliability diagram** with **ECE ≈ 0.12**.

**2. Post-hoc calibration fixes confidence without touching ranking.** Fitting `sigmoid(a * s + b)` on a held-out calibration split learns `a ≈ 0.2`, gently compressing the inflated Naive Bayes log-odds back to true probability scale. Because `a > 0` is strictly monotonic, **ROC-AUC is unchanged to 10 decimal places**, while **ECE drops by >80%** and **Brier Reliability nearly vanishes**.

**3. Parametric Platt vs Non-parametric Isotonic PAVA.** Try the **`cal_size` knob**:
- At **`cal_size = 100`**, 2-parameter **Platt Scaling** stays tight and low-variance, while flexible **Isotonic PAVA** creates jagged steps that slightly overfit small calibration sets.
- At **`cal_size = 1500`**, **Isotonic PAVA** shines—handling arbitrary non-sigmoidal distortions once enough calibration points fill every bin.

**On real data.** On real bankruptcy data, Naive Bayes over 70 correlated financial ratios is badly overconfident: among firms it calls ~99.7% certain to fail, only **~25%** do. Platt scaling on 1,500 held-out firms cuts ECE from **0.076** to **0.005**.""",
)
