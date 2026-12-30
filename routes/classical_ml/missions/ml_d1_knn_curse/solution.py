import numpy as np
from cml_lab.utils import pairwise_sq_dists


def pairwise_distance(A, B, metric="euclidean"):
    """Pairwise distance matrix of shape (len(A), len(B)).
    Supports metric in {"euclidean", "manhattan", "cosine"}.
    """
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    B = np.atleast_2d(np.asarray(B, dtype=np.float64))
    if metric == "euclidean":
        return np.sqrt(pairwise_sq_dists(A, B))
    if metric == "manhattan":
        return np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    if metric == "cosine":
        na = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        nb = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        cos_sim = np.clip((A @ B.T) / (na @ nb.T), -1.0, 1.0)
        return 1.0 - cos_sim
    raise ValueError(f"Unknown metric: {metric}")


def knn_predict(X_train, y_train, X_test, k=5, weights="uniform", metric="euclidean"):
    """k-Nearest Neighbors classifier returning predicted labels of shape (len(X_test),).
    Supports weights in {"uniform", "distance"} and metric in {"euclidean", "manhattan", "cosine"}.
    """
    X_tr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    y_tr = np.asarray(y_train)
    X_te = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
    k_eff = max(1, min(int(k), len(X_tr)))
    D = pairwise_distance(X_te, X_tr, metric=metric)
    idx = np.argsort(D, axis=1, kind="mergesort")[:, :k_eff]
    nbr_d = np.take_along_axis(D, idx, axis=1)
    nbr_y = y_tr[idx]
    if weights == "uniform":
        w = np.ones_like(nbr_d, dtype=np.float64)
    elif weights == "distance":
        has_zero = np.any(nbr_d <= 1e-12, axis=1, keepdims=True)
        inv_d = 1.0 / np.maximum(nbr_d, 1e-12)
        w = np.where(has_zero, (nbr_d <= 1e-12).astype(np.float64), inv_d)
    else:
        raise ValueError(f"Unknown weights: {weights}")
    classes = np.unique(y_tr)
    scores = np.zeros((len(X_te), len(classes)), dtype=np.float64)
    for ci, c in enumerate(classes):
        scores[:, ci] = np.sum(w * (nbr_y == c), axis=1)
    return classes[np.argmax(scores, axis=1)]


def distance_concentration(X):
    """Mean ratio d_min / d_max of nearest-to-farthest non-self Euclidean neighbor across points in X."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    if len(X) < 2:
        return 1.0
    D = pairwise_distance(X, X, metric="euclidean")
    D_min = D.copy()
    np.fill_diagonal(D_min, np.inf)
    d_min = np.min(D_min, axis=1)
    D_max = D.copy()
    np.fill_diagonal(D_max, -np.inf)
    d_max = np.max(D_max, axis=1)
    valid = d_max > 1e-12
    if not np.any(valid):
        return 1.0
    return float(np.mean(d_min[valid] / d_max[valid]))
