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
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    baseline = float(metric_fn(y, predict_fn(X)))
    importances = np.zeros(d, dtype=np.float64)
    X_perm = X.copy()
    for j in range(d):
        orig_col = X[:, j].copy()
        drops = np.empty(int(n_repeats), dtype=np.float64)
        for r in range(int(n_repeats)):
            X_perm[:, j] = orig_col[rng.permutation(n)]
            score = float(metric_fn(y, predict_fn(X_perm)))
            drops[r] = baseline - score
        X_perm[:, j] = orig_col
        importances[j] = float(np.mean(drops))
    return importances


def partial_dependence(predict_fn, X, feature_idx, grid):
    """Partial Dependence Plot (PDP) values over `grid` for column `feature_idx`.

    Replaces column `feature_idx` with each value in `grid` across all rows of X
    and returns the mean prediction at each grid point (1-D float64 array of shape (len(grid),)).
    """
    X = np.asarray(X, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=np.float64)
    X_mod = X.copy()
    pdp = np.empty(len(grid_arr), dtype=np.float64)
    for idx, val in enumerate(grid_arr):
        X_mod[:, int(feature_idx)] = val
        pdp[idx] = float(np.mean(predict_fn(X_mod)))
    return pdp


def exact_shapley_values(predict_fn, x, X_bg):
    """Exact interventional Shapley values over all 2^d feature coalitions (for d <= 8).

    For each coalition S (bitmask), v(S) = mean_{z in X_bg} predict_fn(x_S, z_{~S}).
    phi[i] = sum_{S not containing i} (|S|! (d - |S| - 1)! / d!) * (v(S U {i}) - v(S)).
    Returns 1-D float64 array of shape (d,) summing to predict_fn(x) - mean(predict_fn(X_bg)).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    X_bg = np.asarray(X_bg, dtype=np.float64)
    d = len(x)
    n_masks = 1 << d
    v = np.empty(n_masks, dtype=np.float64)
    for mask in range(n_masks):
        X_coal = X_bg.copy()
        for j in range(d):
            if mask & (1 << j):
                X_coal[:, j] = x[j]
        v[mask] = float(np.mean(predict_fn(X_coal)))

    fact = [math.factorial(k) for k in range(d + 1)]
    weights = [fact[s] * fact[d - s - 1] / fact[d] for s in range(d)]
    phi = np.zeros(d, dtype=np.float64)
    for i in range(d):
        bit = 1 << i
        for mask in range(n_masks):
            if not (mask & bit):
                s = bin(mask).count("1")
                phi[i] += weights[s] * (v[mask | bit] - v[mask])
    return phi
