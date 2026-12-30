META = dict(
    act=6, n=3, year=1992,
    title="Combine diverse learners: Out-of-Fold Stacking",
    tag="Diversity, OOF meta-features & ridge blender",
    minutes=18, concepts=["stacking"], models="",
    brief="""
A linear model has low variance and high bias. A kernel machine captures smooth curves. A deep tree captures sharp axis-aligned interactions but memorizes noise. **Stacking** combines diverse learners via a second-stage meta-learner—provided you never let the meta-learner peek at in-sample training predictions.

Implement the full out-of-fold stacking pipeline in pure NumPy:

1. `build_oof_meta_features(X, y, base_models, k_folds=5, seed=0)` — split `(X, y)` into `k_folds`, fit fresh instances from each factory in `base_models` on `k - 1` folds, predict strictly on the held-out fold to build `Z_oof` of shape `(n, M)`, and finally fit one full model per factory on all of `(X, y)`.
2. `fit_stacking_meta(Z_oof, y, reg_lambda=1.0)` — fit an L2-regularized Ridge meta-learner `(meta_w, meta_b)` with an unpenalized intercept combining the out-of-fold predictions.
3. `stacking_predict(X_test, fitted_full_models, meta_w, meta_b)` — generate test meta-features using `fitted_full_models` and return `Z_test @ meta_w + meta_b`.
""",
    refs=[],
    reads=[
        dict(t="David Wolpert (1992) — Stacked Generalization (Neural Networks)", u="https://doi.org/10.1016/S0893-6080(05)80023-1"),
        dict(t="Leo Breiman (1996) — Stacked Regressions (Machine Learning)", u="https://doi.org/10.1007/BF00117832"),
        dict(t="MLWave — Kaggle Ensembling Guide", u="https://mlwave.com/kaggle-ensembling-guide/"),
    ],
    hints=[
        "`build_oof_meta_features`: permute `np.arange(n)` with `np.random.default_rng(seed)` and split via `np.array_split(perm, k_folds)`. For each fold, fit `factory()` on the other `k - 1` folds and write `model.predict(X[val_idx])` into `Z_oof[val_idx, j]`. After the fold loop, fit each `factory()` once on the full `(X, y)`.",
        "`fit_stacking_meta`: center `Zc = Z_oof - Z_oof.mean(axis=0)` and `yc = y - y.mean()` so the intercept stays unpenalized, solve `(Zc.T @ Zc + reg_lambda * I) @ w = Zc.T @ yc`, and recover `meta_b = y_mean - z_mean @ meta_w`.",
        "`stacking_predict`: stack `[model.predict(X_test) for model in fitted_full_models]` column-wise into `Z_test` of shape `(n_test, M)`, then return `Z_test @ meta_w + meta_b`.",
    ],
    predict=[
        dict(
            id="insample_tree_weight",
            q="If you mistakenly train the Ridge meta-learner (`reg_lambda=1.0`) on **in-sample** training predictions instead of out-of-fold predictions, roughly what weight does it assign to the overfit **deep tree**?",
            lo=0.0, hi=1.0, step=0.05, start=0.35, tol=0.15, unit="",
        ),
        dict(
            id="oof_vs_insample_gain",
            q="On Friedman1 (`noise=1.2`), by roughly how many **RMSE** points does honest **out-of-fold stacking** beat leaky **in-sample stacking** on held-out test data?",
            lo=0.0, hi=2.5, step=0.1, start=0.3, tol=0.45, unit=" RMSE",
        ),
    ],
    knobs=[dict(id="reg_lambda", label="Meta-learner Ridge λ", options=[0.01, 1.0, 20.0], default=1.0)],
    goal="Out-of-fold stacking beats every individual base learner and simple averaging on test RMSE, while exposing how in-sample stacking assigns > 0.85 weight to the overfit deep tree.",
    debrief="""
Stacking works for two distinct reasons—and fails catastrophically if you skip out-of-fold validation:

**1. Diversity beats raw single-model power.** On `Friedman1`, Ridge Linear captures the global linear ramp (`10 x3 + 5 x4`) with almost zero variance, RBF Kernel Ridge captures smooth nonlinearities (`10 sin(π x0 x1)` and `20(x2 − 0.5)²`) at the cost of shrinkage near boundaries, and the Deep Tree captures sharp axis-aligned splits while ignoring irrelevant noise columns. Because their errors are imperfectly correlated, **Out-of-Fold Stacking** edges out the best base learner (RMSE ~1.98 vs ~2.00) and clearly beats simple averaging (~2.23) (which overweights the noisy tree and cannot correct RBF's shrinkage).

**2. In-sample stacking is a guaranteed trap.** The deep tree memorizes the training set (`train RMSE ≈ 0.00`). Handing in-sample predictions to the meta-learner fools Ridge into putting **~99% weight** on the memorizer and ~0% on Ridge and RBF KRR—wrecking test RMSE back to the raw deep tree's error.

**3. L2 regularization stabilizes correlated meta-features.** Because all base learners predict the same target `y`, columns of `Z_oof` are strongly collinear. Ridge (`reg_lambda`) prevents wild positive/negative canceling weights while leaving the intercept unpenalized.

**On real data.** On real hourly bike rentals, simple averaging (**3.00**) is worse than the best single model (**2.45**), because weak models drag it down. The OOF stack gets **2.44**: it learns to trust the strong model and avoids the damage, but adds almost nothing on top.""",
)
