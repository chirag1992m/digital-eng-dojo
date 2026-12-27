META = dict(
    act=2, n=6, kind="incident", run_any=True, year=2023, title="0.85 AUC in dev, 0.52 in production", tag="Debug an evaluation & leakage pipeline",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** A clinical & fraud ML team celebrated stellar offline validation numbers—then watched their model collapse to near-random performance on Day 1 in production:

- Their high-dimensional biomarker pipeline boasted **~0.85 CV ROC-AUC** in notebooks—even when we accidentally fed it **100% pure random Gaussian noise** with zero real signal!
- Their hospital readmission model scored **~0.96 validation AUC**, yet dropped by **~10 points** on unseen patients from a new ward.
- Their fraud threshold tuner proudly reported **99% validation accuracy** on 2%-positive traffic—while letting **40% of fraudulent charges** slip through and costing ~60% more than it should!

Nothing crashes and every metric looks clean. Run the experiment first to compare **this code** against the healthy reference pipeline, commit your root-cause diagnosis, then fix all **three silent evaluation & leakage bugs** so the tests pass.
""",
    refs=[],
    reads=[
        dict(t="Kaufman et al. (2012) — Leakage in Data Mining: Formulation, Detection, and Avoidance", u="https://dl.acm.org/doi/10.1145/2382577.2382579"),
        dict(t="Hastie, Tibshirani & Friedman — ESL, Ch. 7.10.2 (The Wrong and Right Way to Do Cross-Validation)", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="Kapoor & Narayanan (2023) — Leakage and the Reproducibility Crisis in ML-Based Science", u="https://www.sciencedirect.com/science/article/pii/S2666389923001599"),
    ],
    hints=[
        "Look at `cv_feature_selected_auc`: `top_idx` is chosen using correlations with `y` across the **entire** dataset *before* splitting into CV folds! Move correlation screening (and standardization) *inside* each fold using only `(X_tr, y_tr)`.",
        "Look at `evaluate_patient_model`: `groups` is ignored and rows are shuffled randomly across folds, leaking each patient's repeated visits into training. Group rows by unique `groups` so no patient appears in both train and validation.",
        "Look at `pick_best_threshold`: `score = float(np.mean(pred == y))` maximizes raw accuracy! On 2% positives, predicting all-zero gives 98% accuracy. Minimize total expected cost `cost_fp * fp + cost_fn * fn` instead.",
    ],
    predict=[
        dict(
            id="cause",
            q="Why does `cv_feature_selected_auc` report ~0.85 ROC-AUC on 100% pure random Gaussian noise?",
            options=[
                "cv_feature_selected_auc selects top-k features using labels from the entire dataset before splitting CV folds",
                "cv_feature_selected_auc uses too small a ridge penalty in the linear classifier",
                "ROC-AUC is mathematically biased upward whenever the number of features exceeds the sample size",
                "5-fold cross-validation always overfits compared to a single 80/20 holdout split",
            ],
        )
    ],
    knobs=[dict(id="n_features", label="Pure-noise feature count d", options=[300, 1200, 2500], default=1200)],
    debrief="""
Three silent ML evaluation bugs—no tracebacks, no warnings, and every metric looks impressive until production hits:

**1. Pre-CV feature selection leakage (`cv_feature_selected_auc`).** Screening `d = 1,200` (or `2,500`) features against `y` across the *entire* dataset before splitting folds cherry-picks noise columns that happen to correlate with *both* the training and validation labels. Even on **100% pure Gaussian noise**, K-fold CV on those leaked columns reports **~0.85–0.88 ROC-AUC**! Moving feature selection strictly *inside* each training fold (`X[tr], y[tr]`) immediately restores an honest **~0.50 AUC** on pure noise while keeping >0.90 AUC when real signal exists.

**2. Entity/group leakage (`evaluate_patient_model`).** Ignoring `groups` lets 4–5 visits from each patient leak into the training fold while evaluating on that same patient's remaining visit. A 3-NN model memorizes patient fingerprints for **~0.96 AUC**; switching to balanced **GroupKFold** exposes true unseen-patient performance (**~0.87 AUC**).

**3. Accuracy-optimized thresholding on rare positives (`pick_best_threshold`).** Maximizing raw accuracy on 2%-positive fraud data pushes the cutoff up to `~0.22`, boasting **99% accuracy** while missing 40% of all fraud. Minimizing `cost_fp * fp + cost_fn * fn` automatically finds the cost-optimal cutoff near `~0.08`, catching 80% of fraud and cutting the bill from $325 to $205.

**On real data.** The same bug on real data: on 195 Parkinson's voice recordings the leaky pipeline reports **0.82 AUC**. Evaluated on speakers it has never heard, the model gets **0.56**, barely better than a coin flip.""",
)
