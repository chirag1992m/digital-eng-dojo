import numpy as np
from cml_lab.utils import logsumexp, sigmoid


def binary_log_loss_and_grad(X, y, w, b, l2=0.0):
    """Numerically stable L2-regularized binary cross-entropy loss and gradients.
    Loss = mean(logaddexp(0, z) - y * z) + 0.5 * l2 * ||w||_2^2, where z = X @ w + b.
    Penalizes w ONLY (never b).
    Returns (loss, grad_w, grad_b).
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    wa = np.asarray(w, dtype=np.float64)
    bf = float(b)
    lam = float(l2)
    n = len(ya)

    z = Xa @ wa + bf
    nll = float(np.mean(np.logaddexp(0.0, z) - ya * z))
    loss = nll + 0.5 * lam * float(np.dot(wa, wa))

    p = sigmoid(z)
    resid = (p - ya) / n
    grad_w = Xa.T @ resid + lam * wa
    grad_b = float(np.sum(resid))
    return loss, grad_w, grad_b


def fit_logistic(X, y, l2=1e-2, lr=0.2, steps=400):
    """Fit binary logistic regression by gradient descent starting from zeros.
    Returns (w, b, loss_hist) where w has shape (d,), b is float, and len(loss_hist) == steps.
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    d = Xa.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    eta = float(lr)
    loss_hist = []

    for _ in range(int(steps)):
        loss, gw, gb = binary_log_loss_and_grad(Xa, ya, w, b, l2=l2)
        loss_hist.append(loss)
        w = w - eta * gw
        b = b - eta * gb

    return w, float(b), loss_hist


def fit_softmax(X, y, num_classes, l2=1e-2, lr=0.2, steps=400):
    """Fit multiclass softmax regression minimizing L2-regularized cross-entropy:
        mean(logsumexp(Z_i) - Z_{i, y_i}) + 0.5 * l2 * ||W||_F^2, where Z = X @ W + b.
    Penalizes W ONLY (never b).
    Returns (W, b, loss_hist) where W has shape (d, num_classes), b has shape (num_classes,).
    """
    Xa = np.asarray(X, dtype=np.float64)
    yi = np.asarray(y, dtype=np.int64)
    n, d = Xa.shape
    k = int(num_classes)
    lam = float(l2)
    eta = float(lr)
    rows = np.arange(n)

    W = np.zeros((d, k), dtype=np.float64)
    b = np.zeros(k, dtype=np.float64)
    loss_hist = []

    for _ in range(int(steps)):
        Z = Xa @ W + b
        lse = logsumexp(Z, axis=1, keepdims=True)
        nll = float(np.mean(lse[:, 0] - Z[rows, yi]))
        loss = nll + 0.5 * lam * float(np.sum(W * W))
        loss_hist.append(loss)

        P = np.exp(Z - lse)
        P[rows, yi] -= 1.0
        P /= n
        gW = Xa.T @ P + lam * W
        gb = np.sum(P, axis=0)
        W = W - eta * gW
        b = b - eta * gb

    return W, b, loss_hist
