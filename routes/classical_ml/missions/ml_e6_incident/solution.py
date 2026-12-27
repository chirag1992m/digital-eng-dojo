import numpy as np


def _svd_pca(A, n_components):
    """Top right-singular vectors of A and each one's share of the squared total."""
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    return Vt[:n_components], (S**2 / np.sum(S**2))[:n_components]


def fit_pca_uncentered(X, n_components=1):
    """Compress X to n_components numbers per row and rebuild it. Returns (X_rebuilt, components)."""
    X = np.asarray(X, dtype=np.float64)
    offset = np.mean(X, axis=0)
    components, _ = _svd_pca(X - offset, n_components)
    return (X - offset) @ components.T @ components + offset, components


def scale_and_pca(X, n_components=2):
    """PCA scores for a table whose columns use different units. Returns (scores, share_of_variance)."""
    X = np.asarray(X, dtype=np.float64)
    Xc = X - np.mean(X, axis=0)
    Xc = Xc / np.maximum(np.std(X, axis=0), 1e-12)
    components, share = _svd_pca(Xc, n_components)
    return Xc @ components.T, share


def cluster_with_kmeans(X, K, seed=0):
    """k-means labels for the rows of X. Returns (labels, inertia)."""
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best = (None, np.inf)
    for _ in range(8):
        C = X[rng.integers(len(X))][None, :]
        while len(C) < K:
            d = np.min(np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2), axis=1)
            C = np.vstack([C, X[rng.choice(len(X), p=d / np.sum(d))]])
        labels, inertia = _lloyd(X, C)
        if inertia < best[1]:
            best = (labels, inertia)
    return best


def _lloyd(X, C, max_iter=50):
    """Standard k-means iterations from starting centers C."""
    C = C.copy()
    for _ in range(max_iter):
        D = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(D, axis=1)
        new = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else C[k] for k in range(len(C))])
        if np.allclose(new, C):
            break
        C = new
    D = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
    return np.argmin(D, axis=1), float(np.sum(np.min(D, axis=1)))
