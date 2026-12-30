META = dict(
    act=6, n=5, year=2019, title="Models rot silently: covariate & concept shift", tag="PSI, two-sample KS, MMD & adversarial validation",
    minutes=20, concepts=["drift"], models="Used in: credit scoring, fraud and ad monitoring",
    brief="""
A model is a snapshot of the world it was trained on. Two things can change after you deploy it:

- **Covariate shift**: the inputs change. Summer arrives and temperatures move.
- **Concept shift**: the inputs look the same but the answer changes. The same weather now brings more riders.

Labels often arrive late, so monitoring starts with the inputs. You will build four detectors:

1. **PSI** compares binned proportions of one column.
2. **Two-sample KS** finds the largest gap between two empirical CDFs.
3. **MMD** compares whole rows through a kernel: are points closer to their own group than to the other?
4. **Adversarial validation** trains a classifier to tell old rows from new. An AUC of 0.5 means it cannot.

The data is real: hourly weather and bike rentals in Washington DC, 2011 to 2012. The reference is April to June 2011. The knob picks what to compare it with: a **random split** of the same months, **July to September**, or the same months with one column **shuffled**. Shuffling mimics a broken join: every column keeps exactly the same values, but the rows no longer match up.
""",
    refs=[],
    reads=[
        dict(t="Chip Huyen: Data Distribution Shifts and Monitoring", u="https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html"),
        dict(t="Rabanser, Günnemann & Lipton (2019), Failing Loudly: Detecting Dataset Shift", u="https://arxiv.org/abs/1810.11953"),
        dict(t="Google: Rules of Machine Learning", u="https://developers.google.com/machine-learning/guides/rules-of-ml"),
        dict(t="Gretton et al. (2012), A Kernel Two-Sample Test", u="https://jmlr.org/papers/v13/gretton12a.html"),
    ],
    hints=[
        "For PSI, take the edges from `ref` only, then count both samples with `np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1)`. Clip proportions at `eps` before the logarithm.",
        "For KS, evaluate both CDFs at every observed value: `np.searchsorted(sorted_a, grid, side=\"right\") / len(a)`. For MMD, subtract the trace of the within-group kernels, because every point is at distance 0 from itself.",
        "For adversarial validation, every row must be scored by a model that never saw it. Standardize with the training folds only, and use `_quadratic`: without products, a linear classifier cannot see that a correlation has changed.",
    ],
    predict=[
        dict(id="err_ratio", q="A rental model is trained on April to June 2011. In **the same months of 2012**, how many times larger is its error than on held-out days of 2011?", lo=0.5, hi=4.0, step=0.05, start=1.1, tol=0.6, unit="x"),
        dict(id="corr_auc", q="We shuffle one weather column, so every column's PSI and KS stay as low as with no shift. What AUC does **adversarial validation** reach?", lo=0.4, hi=1.0, step=0.01, start=0.5, tol=0.25, unit=""),
    ],
    knobs=[dict(id="shift_type", label="What changed", options=["mean_shift", "corr_shift", "no_shift"], default="mean_shift")],
    goal="Show the shuffled column evading PSI (below 0.2) but not adversarial validation (AUC above 0.75), summer pushing PSI past 0.5, and an AUC near 0.5 with no shift.",
    debrief="""
**Column-by-column checks miss broken relationships.** Shuffling the "feels like" temperature leaves its values untouched, so PSI (**0.03**) and KS (**0.05**) read exactly as they do with no shift. Adversarial validation reaches an AUC of **0.88**, and MMD² rises from **0.0006** to **0.028**. In the scatter plot, a tight line has become a cloud.

**The warmer summer is easy.** July to September gives a PSI of **1.05** on the worst column, far past the usual 0.2 alarm. All four detectors see it.

**The worst failure barely shows in the inputs.** In April to June 2012 the weather is close to a year earlier: worst PSI **0.26**, a borderline alarm. But bike sharing had grown by **53%**, and the model's error rose from **1.86** to **3.82**, about **2×**. The summer of 2011, with a PSI four times as high, raised the error only to about 2.1. That is concept shift, and no input monitor can measure it. You need labels, even a small delayed sample.

**PSI needs a fair comparison.** Compared month by month with a whole spring quarter, temperature PSI is above 0.8 in *every* month, because one month never covers the range of three. An alarm that always rings gets ignored. Compare like with like, and rank alarms by their effect on the predictions.
""",
)
