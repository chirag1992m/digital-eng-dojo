META = dict(
    act=2, n=5, year=2001, title="Cost-sensitive learning & threshold tuning", tag="Class weights, SMOTE & prior correction",
    minutes=20, concepts=["imbalance"], models="",
    brief="""
When fraud occurs in only **2%** of transactions and missing a fraud costs **15x** more than investigating a false alert, a standard logistic classifier with cutoff `0.50` misses over half of all fraud.

Many engineers immediately reach for **50/50 class weighting** or **SMOTE oversampling**—and accidentally destroy probability calibration! Training on a 50/50 effective prior tricks the model into outputting probabilities 7–10x higher than reality, unless you undo the prior shift in log-odds space.

Implement three cost-sensitive & imbalance primitives in pure NumPy:

1. `weighted_logistic_fit(X, y, pos_weight=1.0, l2=1e-2, lr=0.2, steps=400)` — binary logistic regression multiplying positive-class loss and gradient by `pos_weight`.
2. `smote_oversample(X, y, k=5, target_ratio=0.5, seed=0)` — synthetic minority interpolation along `k` nearest minority neighbors.
3. `recalibrate_prior_shift(probs, pi_train, pi_true)` — exact Bayes log-odds correction $\\text{logit}(p_{\\text{cal}}) = \\text{logit}(p) - \\log\\frac{\\pi_{\\text{train}}}{1-\\pi_{\\text{train}}} + \\log\\frac{\\pi_{\\text{true}}}{1-\\pi_{\\text{true}}}$.
""",
    refs=[],
    reads=[
        dict(t="Charles Elkan (2001) — The Foundations of Cost-Sensitive Learning", u="https://cseweb.ucsd.edu/~elkan/rescale.pdf"),
        dict(t="Google ML Crash Course — Imbalanced Datasets", u="https://developers.google.com/machine-learning/crash-course/overfitting/imbalanced-datasets"),
        dict(t="Chawla et al. (2002) — SMOTE: Synthetic Minority Over-sampling Technique", u="https://jair.org/index.php/jair/article/view/10302"),
    ],
    hints=[
        "`weighted_logistic_fit`: set per-sample weights `sw = np.where(y == 1, pos_weight, 1.0)` and normalize gradients by `sum(sw)`. Initializing `b = log(pi_eff / (1 - pi_eff))` where `pi_eff = sum(sw * y) / sum(sw)` lets gradient descent converge cleanly even on 2% positives.",
        "`smote_oversample`: compute `pairwise_sq_dists(X_min)` from `cml_lab.utils`, set the diagonal to `np.inf`, find the `k` nearest minority neighbors for each minority point, then sample `X_min[i] + alpha * (X_min[nbr] - X_min[i])` with `alpha ~ Uniform(0, 1)` until minority share reaches `target_ratio`.",
        "`recalibrate_prior_shift`: clip `probs` into `[1e-12, 1 - 1e-12]`, compute `logit(p) - logit(pi_train) + logit(pi_true)`, and pass through `sigmoid`.",
    ],
    predict=[
        dict(id="mean_prob_wt", q="True fraud prevalence is **2.0%**. After balancing training to **50/50** with class weights (`pos_weight ≈ 49`) — **without** prior correction — what is the **mean predicted probability** (%) on the 2%-positive test set?", lo=2.0, hi=50.0, step=1.0, start=2.0, tol=7.0, unit="%"),
        dict(id="cost_drop", q="Under asymmetric fraud cost (`cost_fn = 15, cost_fp = 1`), by what **percentage** does switching plain logistic regression from threshold `0.50` to the Bayes-optimal cutoff `1/16 = 6.25%` reduce total test cost?", lo=0.0, hi=80.0, step=2.0, start=10.0, tol=15.0, unit="%"),
    ],
    knobs=[dict(id="cost_fn", label="Missed fraud cost (cost_fn, with cost_fp = 1)", options=[5, 15, 40], default=15)],
    goal="At cost_fn = 15, Bayes thresholding cuts plain logistic cost by ≥20%, 50/50 weighting inflates mean predicted prob >4x above 2%, and prior-shift correction restores mean prob within 1.5 pp of 2% while matching low cost.",
    debrief="""
**1. Threshold tuning beats naive `0.50` for free.** A well-calibrated logistic model trained on the true 2% base rate already estimates $P(y = 1 \\mid x)$ accurately. Its poor recall at `0.50` isn't a training failure—it's using the wrong decision cutoff! Moving the threshold to Elkan's Bayes-optimal $t^* = C_{\\text{FP}} / (C_{\\text{FP}} + C_{\\text{FN}}) = 1/16 = 6.25\\%$ slashes total dollar cost by **~50%** without touching a single model weight.

**2. Balancing to 50/50 distorts probabilities dramatically.** Multiplying positive loss by `pos_weight = 49` (or oversampling with SMOTE to 50/50) shifts the learned log-odds upward by `+log(49) = +3.89`. On the real 2%-positive test stream, mean predicted probability jumps from **2.0%** to **~13%**—blowing up Brier score and breaking downstream risk pricing!

**3. Exact Bayes prior-shift correction restores calibration.** Subtracting `logit(pi_train)` and adding `logit(pi_true)` in log-odds space undoes the resampling/weighting distortion algebraically—snapping mean predicted probability back to **~1.6%** (true rate 2.0%) while keeping essentially the same low cost at $t^*$. Try sweeping **`cost_fn`** from `5` to `40`: notice how $t^*$ adapts automatically without ever retraining!

**On real data.** On real bankruptcy data, the plain model at the default 0.5 cutoff costs **777**. Moving the cutoff to the cost-optimal 0.09 brings that to **408**, better than any threshold on the class-weighted model (best **434**). Weighting also inflates the mean predicted probability to **22%** when the true rate is **3.3%**.""",
)
