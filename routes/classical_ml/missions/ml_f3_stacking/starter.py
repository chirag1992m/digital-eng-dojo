import numpy as np


def build_oof_meta_features(X, y, base_models, k_folds=5, seed=0):
    """Generate leak-free out-of-fold meta-features and full-data base models.

    X: (n, d) training features.
    y: (n,) training targets.
    base_models: sequence of M zero-argument factories () -> estimator with .fit(X, y) and .predict(X).
    k_folds: number of cross-validation folds.
    Returns (Z_oof, fitted_full_models) where Z_oof has shape (n, M) and
    fitted_full_models is a list of M estimators each trained on all of (X, y).
    """
    # TODO 1: create deterministic k-fold splits, fit each base model on k-1 folds to predict the held-out fold,
    #         then fit one fresh instance of each base model on the complete (X, y)
    raise NotImplementedError


def fit_stacking_meta(Z_oof, y, reg_lambda=1.0):
    """Fit an L2-regularized Ridge meta-learner with unpenalized intercept on out-of-fold predictions.

    Z_oof: (n, M) out-of-fold meta-feature matrix.
    y: (n,) training targets.
    reg_lambda: non-negative L2 penalty on meta_w (intercept meta_b is unpenalized).
    Returns (meta_w, meta_b) where meta_w has shape (M,) and meta_b is a float.
    """
    # TODO 2: center Z_oof and y, solve (Zc.T @ Zc + reg_lambda * I) @ meta_w = Zc.T @ yc, recover meta_b
    raise NotImplementedError


def stacking_predict(X_test, fitted_full_models, meta_w, meta_b):
    """Predict on X_test by combining fitted_full_models with (meta_w, meta_b).

    Returns 1-D float64 array of shape (len(X_test),).
    """
    # TODO 3: build Z_test from fitted_full_models and return Z_test @ meta_w + meta_b
    raise NotImplementedError
