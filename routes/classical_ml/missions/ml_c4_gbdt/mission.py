META = dict(
    act=3, n=4, year=2001, title="Fit the residuals: Gradient Boosting", tag="Functional gradient descent, Huber & log-loss",
    minutes=20, concepts=["gbdt"], models="",
    brief="""
Jerome Friedman generalized boosting into **functional gradient descent**: at each round $m$, compute the negative gradient (pseudo-residual) $r_i = -\\partial L(y_i, F(x_i)) / \\partial F(x_i)$, fit a shallow regression tree to $r$, optionally refine each leaf value to match the true loss, and take a small shrinkage step $F \\leftarrow F + \\eta \\, h_m(x)$.

A fast shallow `_RegTree(max_depth, min_samples_leaf)` supporting custom leaf callbacks `leaf_fn(leaf_idx)` is provided. Implement two gradient boosting machines:

1. `GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, loss="squared", huber_delta=1.5, subsample=1.0, seed=0)` — supports `"squared"` ($r = y - F$) and outlier-robust `"huber"` ($r = \\text{clip}(y - F, -\\delta, \\delta)$ with median-anchored leaf updates), plus stochastic row subsampling.
2. `GradientBoostingBinaryClassifier(n_estimators=80, learning_rate=0.1, max_depth=3)` — initialized at $F_0 = \\log\\frac{\\bar y}{1 - \\bar y}$, fitting trees to $r = y - \\sigma(F)$ with exact Newton leaf values $\\sum r_i / \\sum p_i (1 - p_i)$.
""",
    refs=[],
    reads=[
        dict(t="Jerome H. Friedman (2001) — Greedy Function Approximation: A Gradient Boosting Machine", u="https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full"),
        dict(t="Terence Parr & Jeremy Howard (Explained.ai) — How to Explain Gradient Boosting", u="https://explained.ai/gradient-boosting/"),
        dict(t="Google MLCC — Gradient Boosted Trees", u="https://developers.google.com/machine-learning/decision-forests/gradient-boosted-trees"),
    ],
    hints=[
        "For `loss='huber'`, initialize `self.init_ = float(np.median(y))` (not `mean`, which outliers pull!). Each round, pass clipped pseudo-residuals `np.clip(raw_err, -delta, delta)` to `_RegTree.fit`, and pass a `leaf_fn(idx)` returning Friedman's exact Huber leaf step: `med = np.median(e); med + np.mean(np.clip(e - med, -delta, delta))`.",
        "For `subsample < 1.0`, draw `sub = rng.choice(n, size=k, replace=False)`, fit the tree on `(X[sub], pseudo)` (using `raw_err = y[sub] - F[sub]`), then update `F += self.learning_rate * tree.predict(X)` on all `n` training rows.",
        "For `GradientBoostingBinaryClassifier`, initialize `p0 = np.clip(np.mean(y), 1e-6, 1 - 1e-6)` and `self.init_ = math.log(p0 / (1 - p0))`. Each round compute `p = sigmoid(F)`, `r = y - p`, `h = p * (1 - p)`, and pass `leaf_fn = lambda idx: np.sum(r[idx]) / max(np.sum(h[idx]), 1e-8)`.",
    ],
    predict=[
        dict(id="huber_gain", q="When **5% of Friedman1 training targets are corrupted by ±35 outliers**, by roughly what **percentage does Huber-loss GBDT cut clean test RMSE** vs Squared-loss GBDT (at `lr = 0.15`)?", lo=0.0, hi=85.0, step=1.0, start=20.0, tol=15.0, unit="%"),
        dict(id="depth_gain", q="On clean Friedman1 (which includes the `10 sin(π x₀ x₁)` interaction), by roughly what **percentage does depth-3 GBDT cut test RMSE** vs depth-1 stumps (purely additive boosting)?", lo=0.0, hi=60.0, step=1.0, start=40.0, tol=12.0, unit="%"),
    ],
    knobs=[dict(id="lr", label="Learning rate (shrinkage)", options=[0.05, 0.15, 0.5], default=0.15)],
    goal="At lr=0.15 on 5%-outlier Friedman1, Huber GBDT cuts clean test RMSE by > 30% vs Squared GBDT; on clean Friedman1, depth-3 beats depth-1 stumps; and binary GBDT beats 88% test accuracy on noisy two-moons.",
    debrief="""
Viewing boosting as **gradient descent in function space** lets you swap losses cleanly without redesigning the tree builder:

- **Squared loss vs Huber loss:** Under squared error, a `+35` corrupted target produces a `+35` residual — 20x bigger than a normal residual — hijacking early tree splits and pulling entire leaf regions away from clean data. Huber loss caps every pseudo-residual at `±delta` and anchors each leaf update at its median, cutting clean test RMSE in half under 5% outliers.
- **Interaction depth:** A sum of depth-1 stumps can only ever form an additive function $\\sum_j g_j(x_j)$, so it cannot capture the $10 \\sin(\\pi x_0 x_1)$ cross-term in Friedman1. Depth-3 trees model up to 3-way interactions and beat stumps by ~14%.
- **Shrinkage (`lr`) & Newton leaves:** Moderate shrinkage (`0.15`) smooths stagewise updates so later trees refine earlier ones instead of overshooting like `0.5`, while binary log-loss Newton leaves $\\sum (y_i - p_i) / \\sum p_i (1 - p_i)$ scale every leaf step by local curvature.

**On real data.** On real hourly bike rentals the depth gap is much larger: stumps stall at RMSE **3.74** while depth-3 trees reach **2.59**. Rush-hour peaks exist only on working days, so hour and working day must interact, and a sum of stumps cannot express that.""",
)
