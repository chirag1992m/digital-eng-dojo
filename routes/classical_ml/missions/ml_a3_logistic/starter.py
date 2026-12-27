import numpy as np
from cml_lab.utils import logsumexp, sigmoid


def binary_log_loss_and_grad(X, y, w, b, l2=0.0):
    """Numerically stable L2-regularized binary cross-entropy loss and gradients.
    Loss = mean(logaddexp(0, z) - y * z) + 0.5 * l2 * ||w||_2^2, where z = X @ w + b.
    Penalizes w ONLY (never b).
    Returns (loss, grad_w, grad_b).
    """
    # TODO 1: compute z = X @ w + b, stable loss via np.logaddexp(0.0, z) - y * z + 0.5*l2*||w||^2,
    # and exact gradients grad_w, grad_b using sigmoid(z)
    raise NotImplementedError


def fit_logistic(X, y, l2=1e-2, lr=0.2, steps=400):
    """Fit binary logistic regression by gradient descent starting from zeros.
    Returns (w, b, loss_hist) where w has shape (d,), b is float, and len(loss_hist) == steps.
    """
    # TODO 2: run `steps` iterations of gradient descent calling binary_log_loss_and_grad
    raise NotImplementedError


def fit_softmax(X, y, num_classes, l2=1e-2, lr=0.2, steps=400):
    """Fit multiclass softmax regression minimizing L2-regularized cross-entropy:
        mean(logsumexp(Z_i) - Z_{i, y_i}) + 0.5 * l2 * ||W||_F^2, where Z = X @ W + b.
    Penalizes W ONLY (never b).
    Returns (W, b, loss_hist) where W has shape (d, num_classes), b has shape (num_classes,).
    """
    # TODO 3: initialize W = zeros((d, num_classes)), b = zeros(num_classes),
    # use logsumexp for stable NLL and probabilities P = exp(Z - lse), and run GD for `steps`
    raise NotImplementedError
