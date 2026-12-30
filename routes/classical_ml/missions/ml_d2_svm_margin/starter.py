import math
import numpy as np


def hinge_loss_and_grad(X, y_pm1, w, b, C=1.0):
    """Exact primal SVM objective 0.5*||w||^2 + C*mean(max(0, 1 - y*(Xw + b)))
    and subgradients (loss, grad_w, grad_b).
    """
    # TODO 1: compute margins y*(Xw + b), hinge loss, and subgradients wrt w and b
    raise NotImplementedError


def fit_linear_svm(X, y_pm1, C=1.0, steps=800, lr=0.1, seed=0):
    """Primal subgradient / Pegasos-style linear SVM solver.
    Returns (w, b, loss_hist).
    """
    # TODO 2: run diminishing-step subgradient updates with ||w|| <= sqrt(2*C) projection
    raise NotImplementedError


def geometric_margin(w):
    """Half-width of the separating margin: 1.0 / ||w||."""
    # TODO 3: return 1.0 / ||w|| safely
    raise NotImplementedError


def find_support_vectors(X, y_pm1, w, b, tol=1e-2):
    """Return 1-D integer indices where y_i * (x_i @ w + b) <= 1.0 + tol."""
    # TODO 4: compute functional margins and return indices <= 1.0 + tol
    raise NotImplementedError
