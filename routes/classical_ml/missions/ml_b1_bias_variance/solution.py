import numpy as np


def bias_variance_decompose(preds_matrix, y_true_noiseless, noise_var=0.0):
    """Exact bias-variance-noise decomposition across repeated training trials.

    preds_matrix: array of shape (n_trials, n_test), predictions f_hat^(t)(x_i).
    y_true_noiseless: array of shape (n_test,), true noiseless target f(x_i).
    noise_var: irreducible noise variance sigma^2 >= 0.

    Uses ddof=0 across trials so that bias2 + variance equals mean((preds - y_true)^2)
    exactly, and total_mse = bias2 + variance + noise_var.
    Returns (bias2, variance, total_mse) as floats.
    """
    preds = np.asarray(preds_matrix, dtype=np.float64)
    y_true = np.asarray(y_true_noiseless, dtype=np.float64)
    mean_pred = np.mean(preds, axis=0)
    bias2 = float(np.mean((mean_pred - y_true) ** 2))
    variance = float(np.mean(np.var(preds, axis=0, ddof=0)))
    total_mse = float(bias2 + variance + float(noise_var))
    return bias2, variance, total_mse


def min_norm_ridge(X_tr, y_tr, X_te, lam=1e-8):
    """SVD-based ridge / minimum-L2-norm linear solver for any shape (p < n, p = n, or p > n).

    X_tr: (n, p) training features.
    y_tr: (n,) training targets.
    X_te: (m, p) test features.
    lam: non-negative L2 penalty strength (lam=0 gives exact minimum-norm pseudoinverse).

    Returns predictions X_te @ w of shape (m,).
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)
    lam_val = float(lam)
    if lam_val <= 0.0:
        cutoff = 1e-12 * (float(s[0]) if s.size > 0 else 1.0)
        factors = np.where(s > cutoff, 1.0 / np.maximum(s, cutoff), 0.0)
    else:
        factors = s / (s * s + lam_val)
    w = Vt.T @ (factors * (U.T @ y_tr))
    return X_te @ w


def random_relu_features(X, W, b):
    """Random ReLU feature map: max(0, X @ W + b).

    X: (n, d) inputs, W: (d, p) random weights, b: (p,) random biases.
    Returns float64 array of shape (n, p).
    """
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.maximum(0.0, X @ W + b)
