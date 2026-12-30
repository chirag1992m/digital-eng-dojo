META = dict(
    act=3, n=2, year=2001, title="Bagging, Random Forests & OOB error", tag="Bootstrap trees, feature subsampling & OOB",
    minutes=18, concepts=["rf"], models="",
    brief="""
A deep regression tree has low bias but high variance: perturb the training sample slightly and its splits change completely. Averaging $B$ trees with variance $\\sigma^2$ and pairwise correlation $\\rho$ gives ensemble variance $\\rho \\sigma^2 + \\frac{1 - \\rho}{B} \\sigma^2$.

Bagging shrinks the second term with bootstrap replicates; **Random Forests** attack the irreducible $\\rho \\sigma^2$ floor by subsampling features at **every node** — and get a free validation score from the **~36.8% Out-of-Bag (OOB)** rows left out of each bootstrap draw.

Implement:

1. `DecisionTreeRegressor(max_depth=8, min_samples_leaf=2, max_features=None, seed=0)` — fast vectorized centered-cumsum MSE split search with node-level feature subsampling.
2. `RandomForestRegressor(n_estimators=40, max_depth=8, max_features="sqrt", seed=0, min_samples_leaf=2)` — bootstrap aggregation tracking `oob_masks_`, `oob_prediction_`, and `oob_score_` (OOB $R^2$) strictly from trees where each row was excluded.
""",
    refs=[],
    reads=[
        dict(t="Leo Breiman (2001) — Random Forests (Machine Learning 45:5–32)", u="https://link.springer.com/article/10.1023/A:1010933404324"),
        dict(t="MLU-Explain — Random Forest", u="https://mlu-explain.github.io/random-forest/"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 15 (Random Forests)", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="Google MLCC — Random Forests", u="https://developers.google.com/machine-learning/decision-forests/random-forests"),
    ],
    hints=[
        "Center `yc = y - np.mean(y)` at each node before computing MSE gain! Since `sum(yc) == 0`, the exact SSE reduction for prefix sum `S_L = np.cumsum(yc[order])[:-1]` simplifies to `(S_L ** 2) * n / (n_left * n_right)` — fast, exact, and immune to cancellation.",
        "Inside `DecisionTreeRegressor`, resample `m_try` candidate feature indices with `rng.choice(d, size=m_try, replace=False)` at **every split node**, not once per tree! For `max_features='sqrt'`, use `max(1, int(math.sqrt(d)))`.",
        "In `RandomForestRegressor.fit`, draw `boot = rng.integers(0, n, size=n)`, build a boolean `oob_mask` that is `True` where row `i` never appeared in `boot`, and accumulate `oob_sum[oob_mask] += tree.predict(X[oob_mask])` and `oob_count[oob_mask] += 1`. Compute `oob_score_ = r2_score(y[valid], oob_prediction_[valid])`.",
    ],
    predict=[
        dict(id="oob_frac", q="In a bootstrap sample of size `n = 320` drawn with replacement, roughly what **percentage of training rows are left Out-of-Bag (OOB)** for each tree?", lo=0.0, hi=100.0, step=1.0, start=50.0, tol=8.0, unit="%"),
        dict(id="rf_gain", q="On Friedman1 (`d = 10`, `noise = 1.5`), by roughly what **percentage does a 50-tree Random Forest (`max_features = 4`) cut test RMSE** relative to a single depth-8 regression tree?", lo=0.0, hi=60.0, step=1.0, start=45.0, tol=12.0, unit="%"),
    ],
    knobs=[dict(id="max_features", label="Features per split (max_features)", options=[2, 4, 10], default=4)],
    goal="A 50-tree Random Forest (max_features=4) cuts test RMSE by > 15% vs a single tree, OOB RMSE tracks held-out test RMSE within 0.45, and feature subsampling lowers average pairwise tree correlation rho vs Bagging (max_features=10).",
    debrief="""
Every size-$n$ bootstrap draw leaves out $(1 - 1/n)^n \\to e^{-1} \\approx \\mathbf{36.8\\%}$ of the training rows. Averaging each row's predictions strictly across the trees that never trained on it yields the **Out-of-Bag (OOB) prediction** — giving an unbiased validation curve alongside training without holding out a separate split.

Bagging (`max_features = d`) already slashes RMSE by averaging noisy bootstrap trees, yet every tree still greedily picks the exact same strongest predictors near the root, leaving high pairwise correlation $\\rho$.

Subsampling features at **every split node** (`max_features = 4`) breaks that symmetry, forcing trees to explore diverse feature combinations and driving down $\\rho$. Push `max_features` too low (e.g. `2` when 5 of 10 Friedman1 features are pure noise) and individual tree bias rises because some splits see only noise columns — the classic bias–correlation tradeoff of Random Forests. Check the knob honestly: on this dataset, where only half the features carry signal, plain Bagging (`10`) actually posts the lowest test RMSE (~2.68 vs ~2.85 at `4`). Lower `ρ` pays off only when single trees stay strong, so `max_features` is a parameter to tune.

**On real data.** On real hourly bike rentals, bagging all 8 features (RMSE **3.13**) beats both a single tree (**3.96**) and a forest limited to 2 features per split (**3.66**). Hour of day dominates this dataset, and small feature subsets often hide it. The default `max_features` is a starting point, not a law.""",
)
