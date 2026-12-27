import numpy as np
from cml_lab.utils import pairwise_sq_dists, roc_auc_exact, sigmoid


def population_stability_index(ref, cur, n_bins=10, eps=1e-6):
    """PSI of one feature: sum over bins of (cur_p - ref_p) * log(cur_p / ref_p).

    Bin edges are the interior quantiles of ref, so each bin holds about 1 / n_bins of ref.
    Proportions are clipped at eps so empty bins stay finite.
    """
    ref = np.asarray(ref, dtype=np.float64)
    cur = np.asarray(cur, dtype=np.float64)
    edges = np.unique(np.quantile(ref, np.arange(1, n_bins) / n_bins))
    B = len(edges) + 1
    ref_p = np.bincount(np.searchsorted(edges, ref, side="left"), minlength=B) / len(ref)
    cur_p = np.bincount(np.searchsorted(edges, cur, side="left"), minlength=B) / len(cur)
    ref_p = np.maximum(ref_p, eps)
    cur_p = np.maximum(cur_p, eps)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def two_sample_ks(a, b):
    """Largest vertical gap between the empirical CDFs of a and b (ties handled exactly)."""
    a = np.sort(np.asarray(a, dtype=np.float64))
    b = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def rbf_mmd_sq(X, Y, gamma=1.0):
    """Unbiased squared Maximum Mean Discrepancy with kernel exp(-gamma * ||x - y||^2). Can dip slightly below 0."""
    n, k = len(X), len(Y)
    Kxx = np.exp(-gamma * pairwise_sq_dists(X, X))
    Kyy = np.exp(-gamma * pairwise_sq_dists(Y, Y))
    Kxy = np.exp(-gamma * pairwise_sq_dists(X, Y))
    within_x = (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1))
    within_y = (np.sum(Kyy) - np.trace(Kyy)) / (k * (k - 1))
    return float(within_x + within_y - 2.0 * np.mean(Kxy))


def _quadratic(Z):
    """Columns of Z plus every product z_i * z_j, so a linear classifier can see correlations."""
    i, j = np.triu_indices(Z.shape[1])
    return np.hstack([Z, Z[:, i] * Z[:, j]])


def adversarial_validation_auc(X_ref, X_cur, seed=0):
    """Cross-validated AUC of a classifier told to separate reference rows (0) from current rows (1).

    5 random folds. In each fold: standardize on the training part, expand with _quadratic, standardize again,
    fit L2 logistic regression, score the held-out part. Returns one AUC over all held-out scores.
    """
    X = np.vstack([X_ref, X_cur]).astype(np.float64)
    y = np.r_[np.zeros(len(X_ref)), np.ones(len(X_cur))]
    fold = np.random.default_rng(seed).permutation(len(X)) % 5
    scores = np.empty(len(X))
    for f in range(5):
        tr, te = fold != f, fold == f
        Z = X
        for expand in (_quadratic, lambda A: A):
            mean, std = Z[tr].mean(axis=0), Z[tr].std(axis=0) + 1e-9
            Z = expand((Z - mean) / std)
        A = np.column_stack([np.ones(len(Z)), Z])
        theta = np.zeros(A.shape[1])
        ridge = 1e-2 * np.eye(A.shape[1])
        for _ in range(8):
            p = sigmoid(A[tr] @ theta)
            H = (A[tr].T * (p * (1.0 - p))) @ A[tr] / tr.sum() + ridge
            theta -= np.linalg.solve(H, A[tr].T @ (p - y[tr]) / tr.sum() + ridge @ theta)
        scores[te] = A[te] @ theta
    return float(roc_auc_exact(y, scores))
