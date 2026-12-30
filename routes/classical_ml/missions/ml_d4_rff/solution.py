import math
import numpy as np


def sample_rff_params(d, D, gamma, seed=0):
    """Sample Random Fourier Feature weights W ~ N(0, 2*gamma*I) of shape (d, D)
    and phase shifts b ~ Uniform(0, 2*pi) of shape (D,).
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, math.sqrt(2.0 * float(gamma)), size=(int(d), int(D)))
    b = rng.uniform(0.0, 2.0 * math.pi, size=(int(D),))
    return W, b


def rff_transform(X, W, b):
    """Explicit Random Fourier Feature map Z = sqrt(2 / D) * cos(X @ W + b)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).ravel()
    D = W.shape[1]
    return math.sqrt(2.0 / D) * np.cos(X @ W + b)


def rff_ridge_fit_predict(X_tr, y_tr, X_te, D=200, gamma=1.0, lam=1e-2, seed=0):
    """Fast primal Ridge Regression in D-dimensional RFF space (D x D linear solve)."""
    X_tr = np.atleast_2d(np.asarray(X_tr, dtype=np.float64))
    y_tr = np.asarray(y_tr, dtype=np.float64).ravel()
    X_te = np.atleast_2d(np.asarray(X_te, dtype=np.float64))
    W, b = sample_rff_params(X_tr.shape[1], int(D), float(gamma), seed=seed)
    Z_tr = rff_transform(X_tr, W, b)
    Z_te = rff_transform(X_te, W, b)
    A = Z_tr.T @ Z_tr + float(lam) * np.eye(int(D), dtype=np.float64)
    w = np.linalg.solve(A, Z_tr.T @ y_tr)
    return Z_te @ w
