META = dict(
    act=2, n=2, year=2010, title="Cross-validation & nested model selection", tag="Stratified, Group, Walk-Forward & Nested CV",
    minutes=20, concepts=["cv_nested"], models="",
    brief="""
A single cross-validation score lies in three classic ways:

1. **Class imbalance** leaves random folds with wildly uneven positive counts (or zero positives!).
2. **Repeated entities** (multiple visits per patient, multiple rows per user) let random K-fold memorize entity identity across train and validation.
3. **Model-selection optimism**: tuning hyperparameters on the *same* CV loop you report selects whoever got luckiest on those folds—even on **100% pure random noise**.

Implement four validation primitives in pure NumPy:

1. `stratified_kfold_indices(y, k=5, seed=0)` — every fold preserves exact class proportions.
2. `group_kfold_indices(groups, k=5)` — no group ever appears in both train and validation, with balanced fold sizes.
3. `walk_forward_splits(n, n_splits=5, min_train=20)` — strictly chronological expanding-window splits (`max(train) < min(val)`).
4. `nested_cv_evaluate(X, y, param_grid, fit_predict_fn, outer_k=5, inner_k=4, seed=0)` — inner CV picks hyperparameters, outer CV evaluates cleanly without selection bias.
""",
    refs=[],
    reads=[
        dict(t="Sebastian Raschka — Model Evaluation, Model Selection, and Algorithm Selection in ML", u="https://sebastianraschka.com/blog/2016/model-evaluation-selection-part1.html"),
        dict(t="Cawley & Talbot (2010) — On Over-fitting in Model Selection and Subsequent Selection Bias", u="https://jmlr.org/papers/v11/cawley10a.html"),
        dict(t="James, Witten, Hastie & Tibshirani — ISLP, Ch. 5 (Resampling Methods)", u="https://www.statlearning.com/"),
    ],
    hints=[
        "`stratified_kfold_indices`: shuffle each class's indices with `default_rng(seed)` and deal them round-robin across the `k` folds (advancing a running `offset` so fold sizes stay equal).",
        "`group_kfold_indices`: sort unique groups by descending sample count and greedily place each group into whichever fold currently has the fewest samples.",
        "`nested_cv_evaluate`: compute `outer_splits = stratified_kfold_indices(y, outer_k, seed)`. Flat CV scores every `param` across `outer_splits` and takes the max. Nested CV runs `inner_splits` inside each outer `train_idx`, picks `best_param`, fits on `train_idx`, and scores on `val_idx`.",
    ],
    predict=[
        dict(id="flat_noise", q="On **100% pure random noise** (`n = 60`, true accuracy 50%), we tune **25 candidate models** using flat 5-fold CV and report the winner's CV accuracy. What accuracy does flat CV falsely report?", lo=45.0, hi=85.0, step=1.0, start=52.0, tol=7.0, unit="%"),
        dict(id="group_gap", q="On `make_grouped_patients` (60 patients × 6 visits), how many **percentage points** higher is naive Random K-fold 3-NN accuracy compared to honest `GroupKFold` accuracy?", lo=0.0, hi=40.0, step=1.0, start=5.0, tol=8.0, unit="pp"),
    ],
    knobs=[dict(id="n_candidates", label="Candidate models tuned", options=[5, 25, 80], default=25)],
    goal="On pure noise (25 candidates), flat CV overstates accuracy by ≥5 pp while nested CV stays near 50%; on grouped patients, random K-fold leaks ≥10 pp over GroupKFold; walk-forward stays strictly chronological.",
    debrief="""
**1. Selection bias is real—even without peeking at test labels.** When you compare 25 (or 80!) candidate models on the same 5-fold CV split of pure noise (`n = 60`), each candidate's accuracy fluctuates around 50% with standard deviation ~6.5 pp. Reporting `max(cv_scores)` cherry-picks the luckiest random fluctuation, falsely boasting **~65% accuracy** on pure noise (and it never comes back down as you add more)! **Nested CV** pays the price of an inner selection loop so the outer folds stay untouched, recovering an honest estimate that scatters around **50%**.

**2. Group leakage fools K-fold effortlessly.** In `make_grouped_patients`, each patient has 6 visits clustered tightly around their personal latent vector. Under random K-fold, 4–5 visits from the *same* patient sit inside the training fold, so 3-NN achieves **~96% accuracy** merely by recognizing returning patients. Holding out entire patients with `group_kfold_indices` exposes true unseen-patient accuracy (**~82%**) — a **~14 pp leakage gap**.

**3. Time flows forward.** For time-ordered data, shuffling leaks tomorrow's regime into yesterday's training window. `walk_forward_splits` enforces `max(train) < min(val)` on every fold.

**On real data.** The leak is not hypothetical. On 195 real voice recordings from 32 speakers, splitting by recording claims **~94%** accuracy at detecting Parkinson's. Splitting by speaker gives **~74%**, slightly *worse* than always answering "Parkinson's" (75%). The first number mostly measures speaker recognition.""",
)
