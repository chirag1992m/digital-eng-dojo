"""A demand forecasting stack looked perfect offline and failed in production. Nothing crashed. There are three silent bugs."""
import numpy as np
from cml_lab.utils import pairwise_sq_dists, standardize_apply, standardize_fit


def _ridge(A, y, C, lam=1.0):
    """Ridge with an unpenalized intercept: fit on (A, y), predict C."""
    mean, center = A.mean(axis=0), float(np.mean(y))
    w = np.linalg.solve((A - mean).T @ (A - mean) + lam * np.eye(A.shape[1]), (A - mean).T @ (y - center))
    return (C - mean) @ w + center


def _base_predictions(A, y, C):
    """Predictions for C from two base models fitted on (A, y): ridge regression and 1-nearest-neighbor."""
    mean, std = standardize_fit(A)
    A, C = standardize_apply(A, mean, std), standardize_apply(C, mean, std)
    nearest = y[np.argmin(pairwise_sq_dists(C, A), axis=1)]
    return np.column_stack([_ridge(A, y, C), nearest])


def fit_stacked_ensemble(X_tr, y_tr, X_te, k_folds=5, seed=0):
    """Stack ridge and 1-NN with a linear meta-learner. Returns (test predictions, [ridge weight, 1-NN weight])."""
    y_tr = np.asarray(y_tr, dtype=np.float64)
    Z = _base_predictions(X_tr, y_tr, X_tr)
    zc, yc = Z - Z.mean(axis=0), y_tr - y_tr.mean()
    w = np.linalg.solve(zc.T @ zc + 1e-3 * np.eye(2), zc.T @ yc)
    b = float(y_tr.mean() - Z.mean(axis=0) @ w)
    return _base_predictions(X_tr, y_tr, X_te) @ w + b, w


def target_encode_category(cat_tr, y_tr, cat_te, smoothing=10.0, k_folds=5, seed=0):
    """Replace each category by its mean target. Returns (train column, test column). Unseen categories get the global mean."""
    cat_tr, cat_te = np.asarray(cat_tr), np.asarray(cat_te)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    size = int(max(cat_tr.max(), cat_te.max())) + 1
    sums = np.bincount(cat_tr, weights=y_tr, minlength=size)
    counts = np.bincount(cat_tr, minlength=size)
    table = np.where(counts > 0, sums / np.maximum(counts, 1), np.mean(y_tr))
    return table[cat_tr], table[cat_te]


def check_feature_drift(X_ref, X_cur, psi_threshold=0.2):
    """One boolean per column: True when its distribution has drifted away from the reference."""
    X_ref, X_cur = np.asarray(X_ref, dtype=np.float64), np.asarray(X_cur, dtype=np.float64)
    return np.abs(X_cur.mean(axis=0) - X_ref.mean(axis=0)) > 1.0
