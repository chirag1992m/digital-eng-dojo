import numpy as np


def ridge_fit(X, y, lam):
    """Exact closed-form Ridge regression penalizing weights w ONLY (never intercept b).
    Centers X and y, solves (Xc^T Xc + lam * I) w = Xc^T yc, and recovers b = y_mean - x_mean @ w.
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    x_mean = np.mean(Xa, axis=0)
    y_mean = float(np.mean(ya))
    Xc = Xa - x_mean
    yc = ya - y_mean
    d = Xc.shape[1]
    lam_f = float(lam)
    if lam_f > 0.0:
        gram = Xc.T @ Xc + lam_f * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(gram, Xc.T @ yc)
    else:
        w = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    b = float(y_mean - np.dot(x_mean, w))
    return w, b


def soft_threshold(rho, lam):
    """Soft-thresholding proximal operator: sign(rho) * max(|rho| - lam, 0).
    Works on scalars (returning float) or NumPy arrays.
    """
    r = np.asarray(rho, dtype=np.float64)
    out = np.sign(r) * np.maximum(np.abs(r) - float(lam), 0.0)
    return float(out) if out.ndim == 0 else out


def elastic_net_cd(X, y, lam, l1_ratio=1.0, max_iter=300, tol=1e-7):
    """Cyclic coordinate descent on centered data minimizing:
        0.5/n * ||y - Xw - b||^2 + lam * l1_ratio * ||w||_1 + 0.5 * lam * (1 - l1_ratio) * ||w||_2^2
    l1_ratio=1.0 gives exact Lasso; l1_ratio=0.0 gives Ridge (matching ridge_fit(X, y, n * lam)).
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n, d = Xa.shape
    x_mean = np.mean(Xa, axis=0)
    y_mean = float(np.mean(ya))
    Xc = Xa - x_mean
    yc = ya - y_mean

    l1_pen = float(lam) * float(l1_ratio)
    l2_pen = float(lam) * (1.0 - float(l1_ratio))
    z = np.sum(Xc * Xc, axis=0) / n

    w = np.zeros(d, dtype=np.float64)
    r = yc.copy()
    for _ in range(int(max_iter)):
        max_change = 0.0
        for j in range(d):
            xj = Xc[:, j]
            old_w = w[j]
            rho_j = float(np.dot(xj, r)) / n + z[j] * old_w
            denom = z[j] + l2_pen
            new_w = float(soft_threshold(rho_j, l1_pen)) / denom if denom > 0.0 else 0.0
            diff = new_w - old_w
            if diff != 0.0:
                r -= xj * diff
                w[j] = new_w
                if abs(diff) > max_change:
                    max_change = abs(diff)
        if max_change < float(tol):
            break

    b = float(y_mean - np.dot(x_mean, w))
    return w, b
