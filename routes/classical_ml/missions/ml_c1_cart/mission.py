META = dict(
    act=3, n=1, year=1984, title="Carve the space with CART", tag="Gini, entropy, O(n log n) splits & pruning",
    minutes=18, concepts=["cart"], models="",
    brief="""
A single decision tree partitions feature space with axis-aligned cuts. Naive split search scans every threshold inside an inner loop in $O(n^2)$ time — and unpruned trees happily memorize every noisy outlier until training accuracy hits 100%.

Implement Classification and Regression Trees (CART) in pure NumPy:

1. `gini_impurity(y)` and `entropy_impurity(y)` — node impurity measures (entropy in base-2 bits).
2. `best_split_classification(X, y, criterion="gini", min_samples_leaf=1)` — vectorized sorted prefix-sum scan in **$O(n \\log n)$ per feature**, never splitting between tied feature values.
3. `DecisionTreeClassifier(max_depth=5, min_samples_leaf=1, ccp_alpha=0.0, criterion="gini")` — recursive tree growing with `fit`, `predict_proba`, `predict`, `n_leaves`, and **Breiman's weakest-link cost-complexity pruning** collapsing subtrees whenever $R(t) - R(T_t) \\le \\alpha (|T_t| - 1)$.
""",
    refs=[],
    reads=[
        dict(t="Breiman, Friedman, Olshen & Stone (1984) — Classification and Regression Trees", u="https://www.taylorfrancis.com/books/mono/10.1201/9781315139470/classification-regression-trees-leo-breiman"),
        dict(t="MLU-Explain — Decision Trees", u="https://mlu-explain.github.io/decision-tree/"),
        dict(t="Google MLCC — Decision Forests", u="https://developers.google.com/machine-learning/decision-forests"),
        dict(t="Hastie, Tibshirani & Friedman — ESL Ch. 9.2 (Tree-Based Methods)", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`best_split_classification`: sort each column `X[:, j]` once, build a `(n, K)` one-hot matrix of sorted labels, and take `np.cumsum(one_hot, axis=0)[:-1]` to get left class counts for every candidate cut in one vectorized pass. Mask out tied adjacent values (`x_sorted[1:] > x_sorted[:-1] + 1e-12`) and enforce `min_samples_leaf` on both sides.",
        "`_impurity_from_counts`: for entropy, compute `np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)` so zero-count classes never trigger `0 * log(0)` warnings.",
        "Cost-complexity pruning (`ccp_alpha`): store `node_risk = (n_t / N) * impurity(t)` on every node. Repeatedly compute `(R(T_t), |T_t|)` bottom-up, find the internal node minimizing `eff_alpha = (R(t) - R(T_t)) / (|T_t| - 1)`, and collapse it into a leaf while `eff_alpha <= ccp_alpha`.",
    ],
    predict=[
        dict(id="unpruned_train", q="On noisy two-moons data (`noise = 0.25`), what **training accuracy** does an unpruned depth-12 CART tree (`ccp_alpha = 0`) reach?", lo=50.0, hi=100.0, step=1.0, start=85.0, tol=8.0, unit="%"),
        dict(id="leaf_cut", q="When cost-complexity pruning selects the best `ccp_alpha` for test accuracy, by what **percentage does the leaf count drop** compared to the unpruned tree?", lo=0.0, hi=100.0, step=1.0, start=30.0, tol=20.0, unit="%"),
    ],
    knobs=[dict(id="noise", label="Two-moons noise", options=[0.12, 0.25, 0.35], default=0.25)],
    goal="At noise=0.25, unpruned depth-12 CART hits >= 97% train accuracy, while cost-complexity pruning slashes leaf count by > 60% and beats the unpruned tree on held-out test accuracy.",
    debrief="""
Sorting each feature once and accumulating class counts with `np.cumsum` drops split search from $O(d n^2)$ to $O(d n \\log n)$ — making a 360-row tree finish in milliseconds instead of seconds.

Without regularization, a depth-12 tree on noisy two-moons data carves tiny rectangular islands around every single mislocated noise point, hitting **~100% training accuracy** with dozens of leaves while degrading generalization on fresh test points.

**Cost-complexity pruning** penalizes every extra leaf by `ccp_alpha`: $R_\\alpha(T) = R(T) + \\alpha |T|$. Because noise-memorizing leaves protect only 1–3 points each, their effective gain per leaf $(R(t) - R(T_t)) / (|T_t| - 1)$ is tiny (typically `0.002–0.010`), whereas real boundary splits along the moon curve carry much larger gains (`> 0.02`). Pruning weakest links first strips away about **two thirds** of the leaves (31 → 10) while lifting held-out test accuracy.

**On real data.** On real white wines the unpruned tree memorizes 600 training rows (**99%**) with 100 leaves and gets **71%** on test. A 3-leaf tree gets **~74%**. The test curve is bumpy in between, which is why α is chosen by cross-validation and not by eye.""",
)
