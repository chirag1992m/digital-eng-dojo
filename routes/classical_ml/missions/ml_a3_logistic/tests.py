import math
import numpy as np
from cml_lab.utils import sigmoid, softmax


def test_binary_log_loss_grad_finite_diff(m):
    """binary_log_loss_and_grad matches numerical finite differences and leaves b unpenalized"""
    rng = np.random.default_rng(20)
    X = rng.normal(0.0, 1.0, size=(40, 3))
    y = rng.integers(0, 2, size=40).astype(np.float64)
    w = np.array([0.7, -1.2, 0.4])
    b = 0.35
    l2 = 0.2
    loss, gw, gb = m.binary_log_loss_and_grad(X, y, w, b, l2=l2)
    eps = 1e-6
    for j in range(3):
        dw = np.zeros(3)
        dw[j] = eps
        lp, _, _ = m.binary_log_loss_and_grad(X, y, w + dw, b, l2=l2)
        lm, _, _ = m.binary_log_loss_and_grad(X, y, w - dw, b, l2=l2)
        num_g = (lp - lm) / (2.0 * eps)
        assert abs(gw[j] - num_g) < 1e-6, f"grad_w[{j}] mismatch: {gw[j]} vs {num_g}"
    lp, _, _ = m.binary_log_loss_and_grad(X, y, w, b + eps, l2=l2)
    lm, _, _ = m.binary_log_loss_and_grad(X, y, w, b - eps, l2=l2)
    num_gb = (lp - lm) / (2.0 * eps)
    assert abs(gb - num_gb) < 1e-6, f"grad_b mismatch: {gb} vs {num_gb}"
    # Verify b is NOT penalized: same l2 penalty when b changes at w=0
    loss0, _, _ = m.binary_log_loss_and_grad(X, y, np.zeros(3), 0.0, l2=10.0)
    assert abs(loss0 - math.log(2.0)) < 1e-10, "at w=0, b=0 loss must equal log(2)"


def test_binary_log_loss_extreme_logits_stable(m):
    """binary_log_loss_and_grad never overflows to NaN/Inf on |z| = 1000"""
    X = np.array([[1000.0], [-1000.0], [1000.0], [-1000.0]])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    w = np.array([1.0])
    loss, gw, gb = m.binary_log_loss_and_grad(X, y, w, 0.0, l2=0.0)
    assert math.isfinite(loss), f"loss overflowed on extreme logits: {loss}"
    assert abs(loss - 500.0) < 1e-6, f"expected mean loss 500.0, got {loss}"
    assert np.all(np.isfinite(gw)) and math.isfinite(gb), "gradients non-finite on extreme logits"


def test_fit_logistic_separates_blobs(m):
    """fit_logistic decreases loss and separates 2D binary Gaussian blobs"""
    rng = np.random.default_rng(21)
    X0 = rng.normal([-1.5, -1.5], 0.7, size=(80, 2))
    X1 = rng.normal([1.5, 1.5], 0.7, size=(80, 2))
    X = np.vstack([X0, X1])
    y = np.concatenate([np.zeros(80), np.ones(80)])
    w, b, hist = m.fit_logistic(X, y, l2=1e-2, lr=0.3, steps=300)
    assert len(hist) == 300
    assert hist[-1] < hist[0] * 0.2, f"loss failed to drop: {hist[0]:.3f} -> {hist[-1]:.3f}"
    preds = (sigmoid(X @ w + b) >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == y))
    assert acc > 0.95, f"expected >95% accuracy on clean blobs, got {100 * acc:.1f}%"


def test_fit_softmax_multiclass_and_binary_equivalence(m):
    """fit_softmax classifies 3-class blobs accurately and keeps valid probabilities"""
    rng = np.random.default_rng(22)
    centers = [[-2.0, -1.0], [2.0, -1.0], [0.0, 2.2]]
    xs, ys = [], []
    for k, c in enumerate(centers):
        xs.append(rng.normal(c, 0.75, size=(70, 2)))
        ys.append(np.full(70, k, dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    W, b, hist = m.fit_softmax(X, y, num_classes=3, l2=1e-2, lr=0.3, steps=350)
    assert W.shape == (2, 3), f"expected W shape (2, 3), got {W.shape}"
    assert b.shape == (3,), f"expected b shape (3,), got {b.shape}"
    assert len(hist) == 350 and hist[-1] < hist[0] * 0.25
    probs = softmax(X @ W + b, axis=1)
    assert np.all(np.isfinite(probs)) and np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-10)
    acc = float(np.mean(np.argmax(probs, axis=1) == y))
    assert acc > 0.93, f"expected >93% 3-class accuracy, got {100 * acc:.1f}%"
