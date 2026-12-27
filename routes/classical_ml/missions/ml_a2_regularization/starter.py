import numpy as np


def ridge_fit(X, y, lam):
    """Exact closed-form Ridge regression penalizing weights w ONLY (never intercept b).
    Centers X and y, solves (Xc^T Xc + lam * I) w = Xc^T yc, and recovers b = y_mean - x_mean @ w.
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    # TODO 1: center X and y, solve (Xc^T Xc + lam * I) w = Xc^T yc, recover b
    raise NotImplementedError


def soft_threshold(rho, lam):
    """Soft-thresholding proximal operator: sign(rho) * max(|rho| - lam, 0).
    Works on scalars (returning float) or NumPy arrays.
    """
    # TODO 2: implement sign(rho) * max(|rho| - lam, 0)
    raise NotImplementedError


def elastic_net_cd(X, y, lam, l1_ratio=1.0, max_iter=300, tol=1e-7):
    """Cyclic coordinate descent on centered data minimizing:
        0.5/n * ||y - Xw - b||^2 + lam * l1_ratio * ||w||_1 + 0.5 * lam * (1 - l1_ratio) * ||w||_2^2
    l1_ratio=1.0 gives exact Lasso; l1_ratio=0.0 gives Ridge (matching ridge_fit(X, y, n * lam)).
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    # TODO 3: center X and y, run cyclic coordinate descent using soft_threshold, recover b
    raise NotImplementedError
