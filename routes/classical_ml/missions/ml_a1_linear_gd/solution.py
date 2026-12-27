import numpy as np


def ols_svd(X, y):
    """Exact ordinary least squares with intercept via SVD on centered data.
    X: array of shape (n, d), y: array of shape (n,).
    Returns (w, b) where w has shape (d,) and b is a float.
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    x_mean = np.mean(Xa, axis=0)
    y_mean = float(np.mean(ya))
    Xc = Xa - x_mean
    yc = ya - y_mean
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    tol = 1e-12 * max(Xc.shape) * (float(s[0]) if s.size > 0 else 1.0)
    s_inv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    w = vt.T @ (s_inv * (u.T @ yc))
    b = float(y_mean - np.dot(x_mean, w))
    return w, b


def condition_number(X):
    """Condition number of centered X: ratio of largest to smallest nonzero singular value.
    Returns a float >= 1.0.
    """
    Xa = np.asarray(X, dtype=np.float64)
    Xc = Xa - np.mean(Xa, axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    if s.size == 0 or s[0] <= 0.0:
        return 1.0
    nonzero = s[s > 1e-12 * s[0]]
    if nonzero.size == 0:
        return 1.0
    return float(nonzero[0] / nonzero[-1])


def gd_linear(X, y, lr, steps, momentum=0.0, nesterov=False):
    """Gradient descent minimizing L(w, b) = 0.5 * mean((X @ w + b - y) ** 2).
    Supports vanilla GD (momentum=0), Polyak heavy-ball (nesterov=False),
    and Nesterov accelerated gradient (nesterov=True).
    Returns (w, b, loss_history) where loss_history has length `steps` (loss after each update).
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n, d = Xa.shape
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    vw = np.zeros(d, dtype=np.float64)
    vb = 0.0
    beta = float(momentum)
    eta = float(lr)
    loss_history = []

    for _ in range(int(steps)):
        if nesterov and beta != 0.0:
            w_eval = w + beta * vw
            b_eval = b + beta * vb
        else:
            w_eval = w
            b_eval = b
        resid = Xa @ w_eval + b_eval - ya
        gw = (Xa.T @ resid) / n
        gb = float(np.mean(resid))
        vw = beta * vw - eta * gw
        vb = beta * vb - eta * gb
        w = w + vw
        b = b + vb
        err = Xa @ w + b - ya
        loss_history.append(float(0.5 * np.mean(err * err)))

    return w, float(b), loss_history
