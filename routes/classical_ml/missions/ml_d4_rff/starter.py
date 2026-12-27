import math
import numpy as np


def sample_rff_params(d, D, gamma, seed=0):
    """Sample Random Fourier Feature weights W ~ N(0, 2*gamma*I) of shape (d, D)
    and phase shifts b ~ Uniform(0, 2*pi) of shape (D,).
    """
    # TODO 1: draw W with std = sqrt(2 * gamma) and b in [0, 2*pi] using np.random.default_rng(seed)
    raise NotImplementedError


def rff_transform(X, W, b):
    """Explicit Random Fourier Feature map Z = sqrt(2 / D) * cos(X @ W + b)."""
    # TODO 2: project X through W, add phase shift b, apply cos, and scale by sqrt(2 / D)
    raise NotImplementedError


def rff_ridge_fit_predict(X_tr, y_tr, X_te, D=200, gamma=1.0, lam=1e-2, seed=0):
    """Fast primal Ridge Regression in D-dimensional RFF space (D x D linear solve)."""
    # TODO 3: sample (W, b), transform X_tr and X_te, solve (Z_tr^T Z_tr + lam*I) w = Z_tr^T y_tr
    raise NotImplementedError
