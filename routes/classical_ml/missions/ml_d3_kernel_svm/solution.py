import numpy as np
from cml_lab.utils import pairwise_sq_dists


def kernel_matrix(X1, X2, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
    """Compute the Gram matrix K(X1, X2) of shape (len(X1), len(X2)).
    Supports kernel in {"linear", "poly", "rbf"}.
    """
    X1 = np.atleast_2d(np.asarray(X1, dtype=np.float64))
    X2 = np.atleast_2d(np.asarray(X2, dtype=np.float64))
    if kernel == "linear":
        return X1 @ X2.T
    if kernel == "poly":
        return (float(gamma) * (X1 @ X2.T) + float(coef0)) ** int(degree)
    if kernel == "rbf":
        return np.exp(-float(gamma) * pairwise_sq_dists(X1, X2))
    raise ValueError(f"Unknown kernel: {kernel}")


def kernel_ridge_fit_predict(X_tr, y_tr, X_te, lam=1e-2, **kernel_kw):
    """Exact dual Kernel Ridge Regression: K_te @ (K_tr + lam*I)^{-1} @ y_tr."""
    X_tr = np.atleast_2d(np.asarray(X_tr, dtype=np.float64))
    y_tr = np.asarray(y_tr, dtype=np.float64).ravel()
    X_te = np.atleast_2d(np.asarray(X_te, dtype=np.float64))
    K_tr = kernel_matrix(X_tr, X_tr, **kernel_kw)
    K_te = kernel_matrix(X_te, X_tr, **kernel_kw)
    alpha = np.linalg.solve(K_tr + float(lam) * np.eye(len(X_tr), dtype=np.float64), y_tr)
    return K_te @ alpha


def dual_svm_fit(X, y_pm1, C=1.0, kernel="rbf", gamma=1.0, degree=3, coef0=1.0, max_iter=300):
    """Simplified SMO dual SVM solver enforcing 0 <= alpha_i <= C and sum(alpha_i * y_i) = 0.
    Returns (alpha, b, sv_idx).
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y = np.asarray(y_pm1, dtype=np.float64).ravel()
    n = len(y)
    alpha = np.zeros(n, dtype=np.float64)
    if n < 2:
        return alpha, 0.0, np.array([], dtype=np.int64)
    c_val = float(C)
    K = kernel_matrix(X, X, kernel=kernel, gamma=gamma, degree=degree, coef0=coef0)
    f_vals = np.zeros(n, dtype=np.float64)
    b = 0.0
    tol = 1e-3
    no_change = 0
    for it in range(int(max_iter)):
        changed = 0
        for i in range(n):
            ei = f_vals[i] + b - y[i]
            ri = y[i] * ei
            if (ri < -tol and alpha[i] < c_val) or (ri > tol and alpha[i] > 0.0):
                if it % 2 == 0:
                    errs = f_vals + b - y
                    diffs = np.abs(errs - ei)
                    diffs[i] = -1.0
                    j = int(np.argmax(diffs))
                else:
                    j = (i + 1 + (it // 2)) % (n - 1)
                    if j >= i:
                        j += 1
                ej = f_vals[j] + b - y[j]
                ai_old, aj_old = alpha[i], alpha[j]
                if y[i] != y[j]:
                    lo = max(0.0, aj_old - ai_old)
                    hi = min(c_val, c_val + aj_old - ai_old)
                else:
                    lo = max(0.0, ai_old + aj_old - c_val)
                    hi = min(c_val, ai_old + aj_old)
                if lo >= hi - 1e-12:
                    continue
                eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                if eta >= -1e-12:
                    continue
                aj_new = aj_old - y[j] * (ei - ej) / eta
                if aj_new > hi:
                    aj_new = hi
                elif aj_new < lo:
                    aj_new = lo
                if abs(aj_new - aj_old) < 1e-6:
                    continue
                ai_new = ai_old + y[i] * y[j] * (aj_old - aj_new)
                da_i = ai_new - ai_old
                da_j = aj_new - aj_old
                b1 = b - ei - y[i] * da_i * K[i, i] - y[j] * da_j * K[i, j]
                b2 = b - ej - y[i] * da_i * K[i, j] - y[j] * da_j * K[j, j]
                if 0.0 < ai_new < c_val:
                    b = b1
                elif 0.0 < aj_new < c_val:
                    b = b2
                else:
                    b = 0.5 * (b1 + b2)
                alpha[i] = ai_new
                alpha[j] = aj_new
                f_vals += (y[i] * da_i) * K[:, i] + (y[j] * da_j) * K[:, j]
                changed += 1
        if changed == 0:
            no_change += 1
            if no_change >= 2:
                break
        else:
            no_change = 0
    free = (alpha > 1e-5) & (alpha < c_val - 1e-5)
    if np.any(free):
        b = float(np.mean(y[free] - f_vals[free]))
    sv_idx = np.where(alpha > 1e-5)[0]
    return alpha, float(b), sv_idx


def dual_svm_predict(X_train, y_train_pm1, alpha, b, X_test, kernel="rbf", gamma=1.0, degree=3, coef0=1.0):
    """Predict labels in {-1, +1} using dual weights alpha and bias b."""
    X_tr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    y_tr = np.asarray(y_train_pm1, dtype=np.float64).ravel()
    alpha = np.asarray(alpha, dtype=np.float64).ravel()
    X_te = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
    K_te = kernel_matrix(X_te, X_tr, kernel=kernel, gamma=gamma, degree=degree, coef0=coef0)
    scores = K_te @ (alpha * y_tr) + float(b)
    return np.where(scores >= 0.0, 1, -1)
