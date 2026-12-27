import numpy as np


def test_hinge_loss_and_grad_exact(m):
    """hinge_loss_and_grad matches exact formula and finite-difference gradients"""
    X = np.array([[1.2, -0.5], [-0.8, 0.3], [2.5, 1.0], [-2.0, -1.5]])
    y = np.array([1.0, -1.0, 1.0, -1.0])
    w = np.array([0.4, -0.2])
    b = 0.1
    C = 2.5
    loss, gw, gb = m.hinge_loss_and_grad(X, y, w, b, C=C)
    margins = y * (X @ w + b)
    want_loss = 0.5 * float(np.dot(w, w)) + C * float(np.mean(np.maximum(0.0, 1.0 - margins)))
    assert abs(loss - want_loss) < 1e-10, f"expected loss {want_loss:.6f}, got {loss:.6f}"
    eps = 1e-6
    for j in range(len(w)):
        wp = w.copy()
        wp[j] += eps
        wm = w.copy()
        wm[j] -= eps
        fd = (m.hinge_loss_and_grad(X, y, wp, b, C=C)[0] - m.hinge_loss_and_grad(X, y, wm, b, C=C)[0]) / (2 * eps)
        assert abs(gw[j] - fd) < 1e-6, f"grad_w[{j}] mismatch: analytic {gw[j]:.6f} vs fd {fd:.6f}"
    fd_b = (m.hinge_loss_and_grad(X, y, w, b + eps, C=C)[0] - m.hinge_loss_and_grad(X, y, w, b - eps, C=C)[0]) / (2 * eps)
    assert abs(gb - fd_b) < 1e-6, f"grad_b mismatch: analytic {gb:.6f} vs fd {fd_b:.6f}"


def test_hinge_ignores_easy_points(m):
    """points strictly beyond the margin contribute zero hinge loss and zero hinge gradient"""
    X = np.array([[5.0, 0.0], [-5.0, 0.0], [20.0, 1.0]])
    y = np.array([1.0, -1.0, 1.0])
    w = np.array([1.0, 0.0])
    b = 0.0
    loss, gw, gb = m.hinge_loss_and_grad(X, y, w, b, C=10.0)
    assert abs(loss - 0.5) < 1e-10, f"only L2 term should remain, got {loss:.6f}"
    assert np.allclose(gw, w, atol=1e-10), f"grad_w should equal w, got {gw}"
    assert abs(gb) < 1e-10, f"grad_b should be 0, got {gb}"


def test_fit_linear_svm_max_margin(m):
    """fit_linear_svm recovers the exact max-margin hyperplane and support vectors on separable data"""
    X = np.array([
        [-2.0, 0.0], [-2.0, 1.0], [-3.5, 0.5],
        [2.0, 0.0], [2.0, 1.0], [3.5, 0.5],
    ])
    y = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    w, b, hist = m.fit_linear_svm(X, y, C=10.0, steps=1000, lr=0.1, seed=0)
    assert hist[-1] < hist[0], "loss history must decrease"
    margin = m.geometric_margin(w)
    assert abs(margin - 2.0) < 0.2, f"expected geometric margin ~2.0, got {margin:.3f}"
    assert abs(w[1]) < 0.1 and abs(b) < 0.15, f"hyperplane should be vertical at x=0, got w={w}, b={b:.3f}"
    sv = set(m.find_support_vectors(X, y, w, b, tol=0.1).tolist())
    assert {0, 1, 3, 4}.issubset(sv) and 2 not in sv and 5 not in sv, f"unexpected support vectors: {sv}"


def test_soft_margin_c_tradeoff(m):
    """smaller C produces wider geometric margin and more support vectors than larger C"""
    rng = np.random.default_rng(3)
    X_pos = rng.normal([1.25, 1.25], 1.0, size=(80, 2))
    X_neg = rng.normal([-1.25, -1.25], 1.0, size=(80, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(80), -np.ones(80)])
    w_lo, b_lo, _ = m.fit_linear_svm(X, y, C=0.1, steps=800, lr=0.1, seed=0)
    w_hi, b_hi, _ = m.fit_linear_svm(X, y, C=20.0, steps=800, lr=0.1, seed=0)
    assert m.geometric_margin(w_lo) > m.geometric_margin(w_hi) * 1.5
    sv_lo = len(m.find_support_vectors(X, y, w_lo, b_lo, tol=1e-2))
    sv_hi = len(m.find_support_vectors(X, y, w_hi, b_hi, tol=1e-2))
    assert sv_lo > sv_hi, f"expected more support vectors at C=0.1 ({sv_lo}) than C=20 ({sv_hi})"


def test_outlier_robustness(m):
    """easy far-away outliers do not degrade Linear SVM test accuracy"""
    rng = np.random.default_rng(9)
    X_neg = rng.normal([-1.5, 0.0], 0.35, size=(50, 2))
    X_pos = rng.normal([1.5, 0.0], 0.35, size=(35, 2))
    X_out = rng.normal([16.0, 0.0], 0.35, size=(15, 2))
    X_tr = np.vstack([X_neg, X_pos, X_out])
    y_tr = np.concatenate([-np.ones(50), np.ones(50)])
    w, b, _ = m.fit_linear_svm(X_tr, y_tr, C=2.0, steps=800, lr=0.1, seed=0)
    X_te = np.vstack([rng.normal([-1.5, 0.0], 0.35, size=(50, 2)), rng.normal([1.5, 0.0], 0.35, size=(50, 2))])
    y_te = np.concatenate([-np.ones(50), np.ones(50)])
    acc = float(np.mean(np.where(X_te @ w + b >= 0.0, 1.0, -1.0) == y_te))
    assert acc > 0.95, f"Linear SVM should stay >95% accurate under easy outliers, got {100 * acc:.1f}%"
