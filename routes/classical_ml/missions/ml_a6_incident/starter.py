"""A linear modeling pipeline shipped clean and predicts garbage. Nothing crashed. There are three silent bugs."""
import numpy as np
from cml_lab.utils import standardize_apply, standardize_fit


def fit_ridge_shifted(X, y, lam):
    """Ridge regression with intercept, solved on the augmented design [1, X]. Returns (w, b)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    A = np.column_stack([np.ones(len(X)), X])
    penalty = float(lam) * np.eye(A.shape[1])
    theta = np.linalg.solve(A.T @ A + penalty, A.T @ y)
    return theta[1:], float(theta[0])


def train_scaled_gd(X_train, y_train, X_test, lr=0.1, steps=300):
    """Standardize features, fit linear regression by gradient descent, return predictions on X_test."""
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    mean, std = standardize_fit(X_train)
    X_s = standardize_apply(X_train, mean, std)
    w = np.zeros(X_s.shape[1])
    b = 0.0
    for _ in range(int(steps)):
        resid = X_s @ w + b - y_train
        w -= lr * (X_s.T @ resid) / len(y_train)
        b -= lr * float(np.mean(resid))
    return X_test @ w + b


def softmax_probs(logits):
    """Row-wise softmax probabilities of shape (n, K)."""
    Z = np.asarray(logits, dtype=np.float64)
    e = np.exp(Z)
    return e / np.sum(e, axis=1, keepdims=True)
