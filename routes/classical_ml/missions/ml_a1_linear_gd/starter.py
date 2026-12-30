import numpy as np


def ols_svd(X, y):
    """Exact ordinary least squares with intercept via SVD on centered data.
    X: array of shape (n, d), y: array of shape (n,).
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    # TODO 1: center X and y, compute thin SVD of Xc, invert singular values above tolerance,
    # solve w = vt.T @ (s_inv * (u.T @ yc)), and recover b = y_mean - x_mean @ w
    raise NotImplementedError


def condition_number(X):
    """Condition number of centered X: ratio of largest to smallest nonzero singular value.
    Returns a float >= 1.0.
    """
    # TODO 2: center X, compute singular values with np.linalg.svd(..., compute_uv=False),
    # filter singular values > 1e-12 * s[0], and return max / min
    raise NotImplementedError


def gd_linear(X, y, lr, steps, momentum=0.0, nesterov=False):
    """Gradient descent minimizing L(w, b) = 0.5 * mean((X @ w + b - y) ** 2).
    Supports vanilla GD (momentum=0), Polyak heavy-ball (nesterov=False),
    and Nesterov accelerated gradient (nesterov=True).
    Returns (w, b, loss_history) where loss_history has length `steps` (loss after each update).
    """
    # TODO 3: initialize w = zeros(d), b = 0.0, velocities vw = zeros(d), vb = 0.0.
    # On each step: compute gradient at (w + momentum*vw, b + momentum*vb) if nesterov else (w, b),
    # update velocity v = momentum * v - lr * grad, update parameters += v, and record loss.
    raise NotImplementedError
