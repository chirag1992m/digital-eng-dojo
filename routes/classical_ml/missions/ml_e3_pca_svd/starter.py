import numpy as np


def pca_fit(X, n_components):
    """Principal components from the SVD of the centered data.

    Returns (mean, components, explained_variance, explained_variance_ratio):
      mean (d,), components (n_components, d) with orthonormal rows, sorted by variance,
      explained_variance (n_components,) using the n - 1 denominator, and its share of total variance.
    Sign convention: the largest-magnitude entry of every component is positive.
    """
    # TODO 1: center X, take the SVD, fix the signs, variance = S^2 / (n - 1),
    #         ratio relative to ALL components, then keep the first n_components
    raise NotImplementedError


def pca_transform(X, mean, components):
    """Coordinates of every row along the components. Shape (n, n_components)."""
    # TODO 2: subtract the mean and project onto the component rows
    raise NotImplementedError


def pca_inverse_transform(Z, mean, components):
    """Map coordinates back to the original d features. Shape (n, d)."""
    # TODO 3: combine the component rows with weights Z and add the mean back
    raise NotImplementedError


def zca_whiten(X, eps=1e-5):
    """Decorrelate with the symmetric map V diag(1 / sqrt(eig + eps)) V^T applied to centered X.

    eig and V come from the covariance of X (n - 1 denominator). Returns an (n, d) array
    with covariance close to the identity, rotated back into the original feature axes.
    """
    # TODO 4: eigendecompose the covariance, build V diag(1 / sqrt(eig + eps)) V^T, apply it to centered X
    raise NotImplementedError
