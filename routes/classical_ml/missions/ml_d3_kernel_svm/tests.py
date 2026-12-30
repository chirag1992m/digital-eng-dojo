import numpy as np
from cml_lab.datasets import make_concentric_circles
from cml_lab.utils import accuracy, train_test_split


def test_kernel_matrix_properties(m):
    """kernel_matrix matches linear, poly, and RBF formulas and yields symmetric PSD Gram matrices"""
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 1.0, size=(12, 3))
    Kl = m.kernel_matrix(X, X, kernel="linear")
    assert np.allclose(Kl, X @ X.T, atol=1e-10)
    Kp = m.kernel_matrix(X, X, kernel="poly", gamma=0.5, degree=2, coef0=1.0)
    assert np.allclose(Kp, (0.5 * (X @ X.T) + 1.0) ** 2, atol=1e-10)
    Kr = m.kernel_matrix(X, X, kernel="rbf", gamma=1.5)
    assert np.allclose(Kr, Kr.T, atol=1e-12), "RBF Gram matrix must be symmetric"
    assert np.allclose(np.diag(Kr), 1.0, atol=1e-12), "RBF diagonal must be 1"
    eigs = np.linalg.eigvalsh(Kr)
    assert np.min(eigs) >= -1e-10, f"RBF Gram matrix must be PSD, got min eig {np.min(eigs)}"


def test_kernel_ridge_circles(m):
    """kernel_ridge_fit_predict separates concentric circles with >95% accuracy using an RBF kernel"""
    X, y01 = make_concentric_circles(n=200, noise=0.08, seed=4)
    y = np.where(y01 == 1, 1.0, -1.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=4)
    scores = m.kernel_ridge_fit_predict(X_tr, y_tr, X_te, lam=1e-2, kernel="rbf", gamma=1.5)
    acc = accuracy(y_te, np.where(scores >= 0.0, 1.0, -1.0))
    assert acc > 0.95, f"RBF Kernel Ridge expected >95% on circles, got {100 * acc:.1f}%"


def test_dual_svm_constraints_and_linear_margin(m):
    """dual_svm_fit satisfies box and equality constraints and solves linear max-margin"""
    X = np.array([[-2.0, 0.0], [-2.0, 1.0], [-3.0, 0.5], [2.0, 0.0], [2.0, 1.0], [3.0, 0.5]])
    y = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    C = 5.0
    alpha, b, sv_idx = m.dual_svm_fit(X, y, C=C, kernel="linear", max_iter=200)
    assert np.all(alpha >= -1e-6) and np.all(alpha <= C + 1e-6), "alpha must lie in [0, C]"
    assert abs(float(np.dot(alpha, y))) < 1e-5, f"sum(alpha * y) must be 0, got {np.dot(alpha, y)}"
    assert len(sv_idx) >= 2 and np.all(alpha[sv_idx] > 1e-5)
    w = (alpha * y) @ X
    assert abs(w[0] - 0.5) < 0.08 and abs(w[1]) < 0.08 and abs(b) < 0.1, f"expected w~(0.5,0), b~0, got w={w}, b={b}"
    preds = m.dual_svm_predict(X, y, alpha, b, X, kernel="linear")
    assert np.array_equal(preds, y.astype(np.int64))


def test_dual_svm_rbf_and_poly_beat_linear(m):
    """RBF and degree-2 Poly dual SVMs exceed 94% on concentric circles where linear is stuck near 50%"""
    X, y01 = make_concentric_circles(n=200, noise=0.08, seed=7)
    y = np.where(y01 == 1, 1, -1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=7)

    a_lin, b_lin, _ = m.dual_svm_fit(X_tr, y_tr, C=1.0, kernel="linear", max_iter=120)
    acc_lin = accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_lin, b_lin, X_te, kernel="linear"))

    a_rbf, b_rbf, sv_rbf = m.dual_svm_fit(X_tr, y_tr, C=2.0, kernel="rbf", gamma=1.5, max_iter=200)
    acc_rbf = accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_rbf, b_rbf, X_te, kernel="rbf", gamma=1.5))

    a_poly, b_poly, _ = m.dual_svm_fit(X_tr, y_tr, C=2.0, kernel="poly", gamma=1.0, degree=2, coef0=1.0, max_iter=200)
    acc_poly = accuracy(y_te, m.dual_svm_predict(X_tr, y_tr, a_poly, b_poly, X_te, kernel="poly", gamma=1.0, degree=2, coef0=1.0))

    assert acc_lin < 0.65, f"linear SVM should fail on circles (<65%), got {100 * acc_lin:.1f}%"
    assert acc_rbf > 0.94, f"RBF dual SVM expected >94%, got {100 * acc_rbf:.1f}%"
    assert acc_poly > 0.94, f"Poly(deg=2) dual SVM expected >94%, got {100 * acc_poly:.1f}%"
    assert abs(float(np.dot(a_rbf, y_tr))) < 1e-4 and len(sv_rbf) > 0
