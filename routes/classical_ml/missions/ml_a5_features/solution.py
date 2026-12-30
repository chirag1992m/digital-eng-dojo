import numpy as np


def poly_features(x, degree):
    """Global polynomial basis [x, x^2, ..., x^degree] without the constant column.
    x: 1-D array of length n. Returns a float64 array of shape (n, degree).
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    powers = np.arange(1, int(degree) + 1)
    return xa[:, None] ** powers[None, :]


def cubic_spline_basis(x, knots):
    """Truncated-power cubic spline basis [x, x^2, x^3, (x - k_1)_+^3, ..., (x - k_K)_+^3].
    x: 1-D array of length n, knots: 1-D array of K interior knots.
    Returns a float64 array of shape (n, 3 + K); any combination has continuous 1st and 2nd derivatives.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    ka = np.asarray(knots, dtype=np.float64).ravel()
    hinge = np.maximum(0.0, xa[:, None] - ka[None, :]) ** 3
    return np.hstack([poly_features(xa, 3), hinge])


def rbf_features(x, centers, gamma):
    """Local Gaussian bumps exp(-gamma * (x - c_j)^2), one column per center. Shape (n, len(centers))."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ca = np.asarray(centers, dtype=np.float64).ravel()
    return np.exp(-float(gamma) * (xa[:, None] - ca[None, :]) ** 2)


def binned_feature_cross(X, n_bins=5, edges=None):
    """One-hot Cartesian product of the binned columns X[:, 0] and X[:, 1].

    edges: optional pair (e0, e1) of n_bins - 1 interior bin edges each. When None, use the
           quantiles of X itself. Pass the TRAINING edges back in to encode validation or test rows.
    A value v lands in bin sum(v > edges). Cell (i, j) is stored in column i * n_bins + j.
    Returns (Z, edges) where Z is float64 of shape (n, n_bins^2) with exactly one 1.0 per row.
    """
    Xa = np.asarray(X, dtype=np.float64)
    B = int(n_bins)
    if edges is None:
        qs = np.arange(1, B) / B
        edges = (np.quantile(Xa[:, 0], qs), np.quantile(Xa[:, 1], qs))
    b0 = np.searchsorted(edges[0], Xa[:, 0], side="left")
    b1 = np.searchsorted(edges[1], Xa[:, 1], side="left")
    cell = b0 * B + b1
    Z = np.zeros((len(Xa), B * B), dtype=np.float64)
    Z[np.arange(len(Xa)), cell] = 1.0
    return Z, edges
