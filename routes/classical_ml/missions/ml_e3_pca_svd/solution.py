import numpy as np


def pca_fit(X, n_components):
    """Principal components from the SVD of the centered data.

    Returns (mean, components, explained_variance, explained_variance_ratio):
      mean (d,), components (n_components, d) with orthonormal rows, sorted by variance,
      explained_variance (n_components,) using the n - 1 denominator, and its share of total variance.
    Sign convention: the largest-magnitude entry of every component is positive.
    """
    X = np.asarray(X, dtype=np.float64)
    mean = np.mean(X, axis=0)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    signs = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])
    Vt = Vt * signs[:, None]
    variance = S**2 / (len(X) - 1)
    ratio = variance / np.sum(variance)
    k = int(n_components)
    return mean, Vt[:k], variance[:k], ratio[:k]


def pca_transform(X, mean, components):
    """Coordinates of every row along the components. Shape (n, n_components)."""
    return (np.asarray(X, dtype=np.float64) - mean) @ components.T


def pca_inverse_transform(Z, mean, components):
    """Map coordinates back to the original d features. Shape (n, d)."""
    return Z @ components + mean


def zca_whiten(X, eps=1e-5):
    """Decorrelate with the symmetric map V diag(1 / sqrt(eig + eps)) V^T applied to centered X.

    eig and V come from the covariance of X (n - 1 denominator). Returns an (n, d) array
    with covariance close to the identity, rotated back into the original feature axes.
    """
    X = np.asarray(X, dtype=np.float64)
    Xc = X - np.mean(X, axis=0)
    cov = Xc.T @ Xc / (len(X) - 1)
    eig, V = np.linalg.eigh(cov)
    eig = np.maximum(eig, 0.0)
    W = V @ np.diag(1.0 / np.sqrt(eig + eps)) @ V.T
    return Xc @ W
