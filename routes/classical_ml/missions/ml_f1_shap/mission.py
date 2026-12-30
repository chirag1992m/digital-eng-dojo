META = dict(
    act=6, n=1, year=2017,
    title="Fair credit: Permutation & Exact Shapley Values",
    tag="Permutation importance, PDP & Shapley axioms",
    minutes=18, concepts=["shap"], models="",
    brief="""
A model makes accurate predictions, yet stakeholders need to know *why*. Naive feature importance scores silently distort credit when features are correlated or interact nonlinearly.

Implement three core interpretability primitives from scratch in NumPy:

1. `permutation_importance(predict_fn, X, y, metric_fn, n_repeats=10, seed=0)` — measure each feature's mean drop `baseline - permuted` in a higher-is-better `metric_fn(y, pred)` when column `j` is randomly shuffled across `n_repeats` draws.
2. `partial_dependence(predict_fn, X, feature_idx, grid)` — compute the Partial Dependence curve by clamping column `feature_idx` to each grid value across all rows of `X` and averaging predictions.
3. `exact_shapley_values(predict_fn, x, X_bg)` — compute exact interventional coalitional Shapley values across all `2^d` feature subsets (for `d <= 8`), weighted by $|S|!(d - |S| - 1)! / d!$, satisfying **Efficiency** (`sum(phi) == f(x) - E[f(X_bg)]`), **Symmetry**, **Dummy**, and **Additivity**.
""",
    refs=[],
    reads=[
        dict(t="Lundberg & Lee (2017) — A Unified Approach to Interpreting Model Predictions (SHAP)", u="https://arxiv.org/abs/1705.07874"),
        dict(t="Christoph Molnar — Interpretable Machine Learning", u="https://christophm.github.io/interpretable-ml-book/"),
        dict(t="Shapley (1953) — A Value for n-Person Games", u="https://doi.org/10.1515/9781400881970-018"),
    ],
    hints=[
        "`permutation_importance`: evaluate `baseline = metric_fn(y, predict_fn(X))` once. For each column `j`, copy `X`, replace column `j` with `X[rng.permutation(n), j]` for `n_repeats` trials, and record the mean of `baseline - metric_fn(y, predict_fn(X_perm))`.",
        "`partial_dependence`: allocate `X_mod = X.copy()`. For each `g` in `grid`, set `X_mod[:, feature_idx] = g` and record `float(np.mean(predict_fn(X_mod)))`.",
        "`exact_shapley_values`: first precompute `v[mask] = mean(predict_fn(X_coal))` for every bitmask `0 <= mask < (1 << d)` where bits in `mask` take values from `x` and unset bits stay at `X_bg`. Then for each feature `i`, sum `weights[|S|] * (v[mask | (1 << i)] - v[mask])` over all masks with bit `i` unset.",
    ],
    predict=[
        dict(
            id="pi_drop_pct",
            q="When feature `x4` is a `0.95`-correlated twin of `x0` in a Ridge interaction model, by roughly what **percentage** does `x0`'s permutation importance shrink compared to `corr = 0.0`?",
            lo=0.0, hi=90.0, step=5.0, start=20.0, tol=18.0, unit="%",
        ),
        dict(
            id="pdp_slope",
            q="For `f(x) = 3*x0 + 2*x1 + 4*x0*x1 + 0*x2 + 1.5*x3` on zero-mean features, what is the average slope of `x0`'s **Partial Dependence Plot (PDP)** across `[-2, 2]` (despite the `+4*x0*x1` interaction)?",
            lo=0.0, hi=10.0, step=0.5, start=7.0, tol=1.2, unit="",
        ),
    ],
    knobs=[dict(id="corr", label="Twin correlation ρ(x0, x4)", options=[0.0, 0.7, 0.95], default=0.95)],
    goal="Exact Shapley satisfies Efficiency (< 1e-12) and Dummy (= 0.0), PDP averages out the x0*x1 interaction while ICE reveals crossing slopes, and correlated twin x4 shrinks x0's permutation importance by > 40%.",
    debrief="""
Three sharp lessons about model interpretability show up immediately in the plots:

**1. Exact Shapley values uniquely guarantee fair coalitional credit.** Across all $2^d$ coalitions, the factorial weighting $|S|!(d-|S|-1)!/d!$ makes $\\sum_i \\phi_i = f(x) - \\mathbb{E}[f(X_{\\text{bg}})]$ hold to floating-point precision (`< 1e-12`), gives unused dummy feature `x2` an exact `0.0` attribution, treats symmetric players identically, and splits additive models cleanly.

**2. Permutation importance shrinks sharply on correlated twins.** When `x4` mirrors `x0` at `ρ = 0.95`, Ridge splits the signal across both twins. Shuffling `x0` alone leaves `x4` intact to cover for it, slashing `x0`'s permutation importance by **~48%** (about half!)—and demoting `x0` far behind `x1`—while mean |Shapley| splits the credit visibly across the pair (`x0` ≈ 0.71, `x4` ≈ 0.54).

**3. PDP averages away opposing interactions; ICE exposes them.** Because `E[x1] = 0`, the `+4*x0*x1` interaction cancels out completely in the marginal average, leaving `x0`'s PDP as a plain line of slope **3.0**. Plotting individual **ICE** curves (`x1 ≈ +1.5` with slope **+9.0** vs `x1 ≈ −1.5` with slope **−3.0**) immediately uncovers the hidden crossing interaction.

**On real data.** In real white wines, density and residual sugar are correlated at **0.85**, because sugar makes wine denser. Both methods split credit between them, so neither share means much alone. Permutation importance also calls sulphates nearly useless (**0.4%**) while mean |Shapley| gives them **3%**: one squares small effects away, the other does not.""",
)
