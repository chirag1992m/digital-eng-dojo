import numpy as np
from cml_lab.utils import pairwise_sq_dists, standardize_apply, standardize_fit


def fit_rbf_classifier(X_tr, y_pm1, gamma=None, lam=0.1):
    """RBF kernel ridge classifier for labels -1 / +1. gamma defaults to 1 / number of features.
    Returns a function predict(X) giving labels in {-1, +1}.
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    y = np.asarray(y_pm1, dtype=np.float64)
    gamma = 1.0 / X_tr.shape[1] if gamma is None else float(gamma)
    mean, std = standardize_fit(X_tr)
    prep = lambda A: standardize_apply(np.asarray(A, dtype=np.float64), mean, std)
    Z = prep(X_tr)
    K = np.exp(-gamma * pairwise_sq_dists(Z, Z))
    offset = float(np.mean(y))
    alpha = np.linalg.solve(K + lam * np.eye(len(y)), y - offset)

    def predict(X):
        scores = np.exp(-gamma * pairwise_sq_dists(prep(X), Z)) @ alpha + offset
        return np.where(scores >= 0.0, 1, -1)

    return predict


def knn_predict_mixed(X_tr, y_tr, X_te, k=5):
    """Majority vote of the k nearest training rows for 0/1 labels. Columns may use different units."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    mean, std = standardize_fit(X_tr)
    X_tr = standardize_apply(X_tr, mean, std)
    X_te = standardize_apply(X_te, mean, std)
    nearest = np.argsort(pairwise_sq_dists(X_te, X_tr), axis=1, kind="stable")[:, :k]
    return (np.mean(np.asarray(y_tr)[nearest], axis=1) > 0.5).astype(np.int64)


def gp_predict_noisy(X_tr, y_tr, X_te, lengthscale=1.0, noise_var=0.05):
    """GP regression mean and variance of the smooth curve at X_te, from observations with noise variance noise_var."""
    scale = 0.5 / lengthscale**2
    K = np.exp(-scale * pairwise_sq_dists(X_tr, X_tr))
    K_s = np.exp(-scale * pairwise_sq_dists(X_te, X_tr))
    A = K + 1e-10 * np.eye(len(X_tr))
    A += noise_var * np.eye(len(X_tr))
    mu = K_s @ np.linalg.solve(A, y_tr)
    var = 1.0 - np.sum(K_s * np.linalg.solve(A, K_s.T).T, axis=1)
    return mu, np.maximum(var, 0.0)
