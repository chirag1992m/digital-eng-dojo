import numpy as np


def poly_features(x, degree):
    """Global polynomial basis [x, x^2, ..., x^degree] without the constant column.
    x: 1-D array of length n. Returns a float64 array of shape (n, degree).
    """
    # TODO 1: stack x**1 ... x**degree as columns (no constant column)
    raise NotImplementedError


def cubic_spline_basis(x, knots):
    """Truncated-power cubic spline basis [x, x^2, x^3, (x - k_1)_+^3, ..., (x - k_K)_+^3].
    x: 1-D array of length n, knots: 1-D array of K interior knots.
    Returns a float64 array of shape (n, 3 + K); any combination has continuous 1st and 2nd derivatives.
    """
    # TODO 2: poly_features(x, 3) followed by one max(0, x - k)**3 column per knot
    raise NotImplementedError


def rbf_features(x, centers, gamma):
    """Local Gaussian bumps exp(-gamma * (x - c_j)^2), one column per center. Shape (n, len(centers))."""
    # TODO 3: exp(-gamma * squared distance) from every x to every center
    raise NotImplementedError


def binned_feature_cross(X, n_bins=5, edges=None):
    """One-hot Cartesian product of the binned columns X[:, 0] and X[:, 1].

    edges: optional pair (e0, e1) of n_bins - 1 interior bin edges each. When None, use the
           quantiles of X itself. Pass the TRAINING edges back in to encode validation or test rows.
    A value v lands in bin sum(v > edges). Cell (i, j) is stored in column i * n_bins + j.
    Returns (Z, edges) where Z is float64 of shape (n, n_bins^2) with exactly one 1.0 per row.
    """
    # TODO 4: bin both columns with the edges (quantiles when edges is None), then one-hot b0 * n_bins + b1
    raise NotImplementedError
