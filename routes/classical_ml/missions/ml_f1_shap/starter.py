import math
import numpy as np


def permutation_importance(predict_fn, X, y, metric_fn, n_repeats=10, seed=0):
    """Permutation feature importance: mean drop in metric_fn(y, pred) when column j is shuffled.

    predict_fn: callable mapping (n, d) array -> (n,) predictions.
    X: (n, d) feature matrix.
    y: (n,) targets.
    metric_fn: higher-is-better metric callable(y_true, y_pred) -> float.
    Returns 1-D float64 array of shape (d,) with mean metric drop per feature.
    """
    # TODO 1: compute baseline metric, then for each column j shuffle it n_repeats times
    #         using np.random.default_rng(seed) and average (baseline - permuted_score)
    raise NotImplementedError


def partial_dependence(predict_fn, X, feature_idx, grid):
    """Partial Dependence Plot (PDP) values over `grid` for column `feature_idx`.

    Replaces column `feature_idx` with each value in `grid` across all rows of X
    and returns the mean prediction at each grid point (1-D float64 array of shape (len(grid),)).
    """
    # TODO 2: copy X, clamp column feature_idx to each grid point, record mean(predict_fn(X_mod))
    raise NotImplementedError


def exact_shapley_values(predict_fn, x, X_bg):
    """Exact interventional Shapley values over all 2^d feature coalitions (for d <= 8).

    For each coalition S (bitmask), v(S) = mean_{z in X_bg} predict_fn(x_S, z_{~S}).
    phi[i] = sum_{S not containing i} (|S|! (d - |S| - 1)! / d!) * (v(S U {i}) - v(S)).
    Returns 1-D float64 array of shape (d,) summing to predict_fn(x) - mean(predict_fn(X_bg)).
    """
    # TODO 3: evaluate v[mask] for all 2^d masks, then compute weighted marginal contributions phi[i]
    raise NotImplementedError
