import math
import numpy as np
from cml_lab.datasets import make_two_moons
from cml_lab.utils import accuracy, pairwise_sq_dists, train_test_split


def test_rff_params_distribution_and_seed(m):
    """sample_rff_params returns exact shapes, variance 2*gamma, phase in [0, 2*pi], and determinism"""
    W1, b1 = m.sample_rff_params(4, 2000, gamma=1.5, seed=7)
    W2, b2 = m.sample_rff_params(4, 2000, gamma=1.5, seed=7)
    assert W1.shape == (4, 2000) and b1.shape == (2000,)
    assert np.allclose(W1, W2) and np.allclose(b1, b2)
    assert abs(float(np.var(W1)) - 3.0) < 0.25, f"expected Var(W) ~ 2*gamma = 3.0, got {np.var(W1):.3f}"
    assert np.min(b1) >= 0.0 and np.max(b1) <= 2.0 * math.pi


def test_bochner_kernel_approximation(m):
    """Z @ Z.T converges to the exact RBF Gram matrix as D increases"""
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 1.0, size=(40, 3))
    gamma = 0.8
    K_true = np.exp(-gamma * pairwise_sq_dists(X, X))

    W32, b32 = m.sample_rff_params(3, 32, gamma=gamma, seed=0)
    Z32 = m.rff_transform(X, W32, b32)
    err32 = float(np.sqrt(np.mean((Z32 @ Z32.T - K_true) ** 2)))

    W1024, b1024 = m.sample_rff_params(3, 1024, gamma=gamma, seed=0)
    Z1024 = m.rff_transform(X, W1024, b1024)
    err1024 = float(np.sqrt(np.mean((Z1024 @ Z1024.T - K_true) ** 2)))
    max1024 = float(np.max(np.abs(Z1024 @ Z1024.T - K_true)))

    assert Z1024.shape == (40, 1024)
    assert err1024 < 0.05, f"expected RMSE < 0.05 at D=1024, got {err1024:.4f}"
    assert max1024 < 0.22, f"expected max error < 0.22 at D=1024, got {max1024:.4f}"
    assert err32 / err1024 > 3.5, f"error should drop ~sqrt(32)=5.7x from D=32 to D=1024, got {err32 / err1024:.2f}x"


def test_rff_ridge_matches_exact_kernel_ridge(m):
    """rff_ridge_fit_predict solves two moons accurately and matches exact RBF Kernel Ridge"""
    X, y01 = make_two_moons(n=300, noise=0.14, seed=2)
    y = np.where(y01 == 1, 1.0, -1.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=2)
    gamma, lam = 1.5, 1e-2

    pred_rff = m.rff_ridge_fit_predict(X_tr, y_tr, X_te, D=256, gamma=gamma, lam=lam, seed=0)
    K_tr = np.exp(-gamma * pairwise_sq_dists(X_tr, X_tr))
    K_te = np.exp(-gamma * pairwise_sq_dists(X_te, X_tr))
    pred_exact = K_te @ np.linalg.solve(K_tr + lam * np.eye(len(X_tr)), y_tr)

    acc = accuracy(y_te, np.where(pred_rff >= 0.0, 1.0, -1.0))
    assert acc > 0.94, f"expected >94% accuracy on two moons, got {100 * acc:.1f}%"
    diff = float(np.mean(np.abs(pred_rff - pred_exact)))
    assert diff < 0.15, f"RFF Ridge predictions drifted too far from exact RBF Kernel Ridge: MAE={diff:.3f}"


def test_rff_primal_dual_woodbury_identity(m):
    """primal D x D solve in rff_ridge_fit_predict matches the exact dual n x n solve on Z Z^T"""
    rng = np.random.default_rng(5)
    X_tr = rng.normal(0.0, 1.0, size=(30, 4))
    y_tr = np.sin(X_tr[:, 0]) + 0.5 * X_tr[:, 1]
    X_te = rng.normal(0.0, 1.0, size=(12, 4))
    D, gamma, lam = 64, 0.7, 0.05
    got = m.rff_ridge_fit_predict(X_tr, y_tr, X_te, D=D, gamma=gamma, lam=lam, seed=9)
    W, b = m.sample_rff_params(4, D, gamma, seed=9)
    Z_tr = m.rff_transform(X_tr, W, b)
    Z_te = m.rff_transform(X_te, W, b)
    dual = (Z_te @ Z_tr.T) @ np.linalg.solve(Z_tr @ Z_tr.T + lam * np.eye(len(X_tr)), y_tr)
    assert np.allclose(got, dual, atol=1e-9), "primal RFF ridge solve did not match dual Woodbury identity"
