import math
import numpy as np


def hinge_loss_and_grad(X, y_pm1, w, b, C=1.0):
    """Exact primal SVM objective 0.5*||w||^2 + C*mean(max(0, 1 - y*(Xw + b)))
    and subgradients (loss, grad_w, grad_b).
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y = np.asarray(y_pm1, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()
    b = float(b)
    n = len(y)
    margins = y * (X @ w + b)
    hinge = np.maximum(0.0, 1.0 - margins)
    loss = 0.5 * float(np.dot(w, w)) + float(C) * float(np.mean(hinge))
    active = (margins < 1.0).astype(np.float64)
    scale = float(C) / n
    grad_w = w - scale * (X.T @ (active * y))
    grad_b = -scale * float(np.sum(active * y))
    return float(loss), grad_w, float(grad_b)


def fit_linear_svm(X, y_pm1, C=1.0, steps=800, lr=0.1, seed=0):
    """Primal subgradient / Pegasos-style linear SVM solver.
    Returns (w, b, loss_hist).
    """
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y = np.asarray(y_pm1, dtype=np.float64).ravel()
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    c_val = float(C)
    lr_base = float(lr) / math.sqrt(max(1.0, c_val / 4.0))
    radius = math.sqrt(2.0 * max(c_val, 1e-12))
    batch_size = min(n, 128)
    loss_hist = []
    best_loss = float("inf")
    best_w = w.copy()
    best_b = b
    w_acc = np.zeros(d, dtype=np.float64)
    b_acc = 0.0
    avg_count = 0
    avg_start = max(1, int(steps) // 2)
    for t in range(1, int(steps) + 1):
        if batch_size < n:
            idx = rng.integers(0, n, size=batch_size)
            _, gw, gb = hinge_loss_and_grad(X[idx], y[idx], w, b, C=c_val)
            loss, _, _ = hinge_loss_and_grad(X, y, w, b, C=c_val)
        else:
            loss, gw, gb = hinge_loss_and_grad(X, y, w, b, C=c_val)
        loss_hist.append(loss)
        if loss < best_loss:
            best_loss = loss
            best_w = w.copy()
            best_b = b
        eta = lr_base / (1.0 + 0.01 * t)
        w = w - eta * gw
        b = b - eta * gb
        norm_w = float(np.linalg.norm(w))
        if norm_w > radius:
            w = w * (radius / norm_w)
        if t >= avg_start:
            w_acc += w
            b_acc += b
            avg_count += 1
    if avg_count > 0:
        w_avg = w_acc / avg_count
        b_avg = b_acc / avg_count
        avg_loss, _, _ = hinge_loss_and_grad(X, y, w_avg, b_avg, C=c_val)
        if avg_loss < best_loss:
            best_w, best_b = w_avg, b_avg
    return best_w, float(best_b), np.asarray(loss_hist, dtype=np.float64)


def geometric_margin(w):
    """Half-width of the separating margin: 1.0 / ||w||."""
    norm = float(np.linalg.norm(np.asarray(w, dtype=np.float64)))
    return float(1.0 / max(norm, 1e-12))


def find_support_vectors(X, y_pm1, w, b, tol=1e-2):
    """Return 1-D integer indices where y_i * (x_i @ w + b) <= 1.0 + tol."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    y = np.asarray(y_pm1, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()
    margins = y * (X @ w + float(b))
    return np.where(margins <= 1.0 + float(tol))[0]
