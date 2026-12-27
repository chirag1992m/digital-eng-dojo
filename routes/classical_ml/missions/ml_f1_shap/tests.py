import numpy as np
from cml_lab.utils import r2_score


def _interaction_model(X):
    return 3.0 * X[:, 0] + 2.0 * X[:, 1] + 4.0 * X[:, 0] * X[:, 1] + 1.5 * X[:, 3]


def test_permutation_importance_ordering_and_dummy(m):
    """permutation_importance ranks strong features first and assigns 0 to unused features"""
    rng = np.random.default_rng(3)
    X = rng.normal(0.0, 1.0, size=(250, 4))
    y = 4.0 * X[:, 0] + 1.5 * X[:, 1] + 0.0 * X[:, 2] + 0.5 * X[:, 3]
    pred_fn = lambda Z: 4.0 * Z[:, 0] + 1.5 * Z[:, 1] + 0.5 * Z[:, 3]
    imp = m.permutation_importance(pred_fn, X, y, r2_score, n_repeats=15, seed=0)
    assert imp.shape == (4,)
    assert abs(imp[2]) < 1e-12, f"unused dummy feature must have 0 importance, got {imp[2]}"
    assert imp[0] > imp[1] > imp[3] > 0.0, f"expected imp[0] > imp[1] > imp[3] > 0, got {imp}"


def test_partial_dependence_linear_and_interaction(m):
    """partial_dependence matches analytical marginal expectations on linear and interaction models"""
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(200, 4))
    X[:, 1] -= np.mean(X[:, 1])  # exact zero mean on x1
    grid = np.linspace(-2.0, 2.0, 9)
    pdp = m.partial_dependence(_interaction_model, X, 0, grid)
    assert pdp.shape == (9,)
    # E[3*g + 2*x1 + 4*g*x1 + 1.5*x3] = 3*g + 1.5*mean(x3) since mean(x1) == 0
    want = 3.0 * grid + 1.5 * float(np.mean(X[:, 3]))
    assert np.allclose(pdp, want, atol=1e-10), f"PDP mismatch: expected {want}, got {pdp}"


def test_shapley_efficiency_and_dummy(m):
    """exact_shapley_values satisfies Efficiency (< 1e-12) and Dummy (= 0.0) on nonlinear interactions"""
    rng = np.random.default_rng(11)
    X_bg = rng.normal(0.0, 1.0, size=(80, 5))
    x = np.array([1.4, -0.8, 3.7, 0.5, -2.1], dtype=np.float64)
    phi = m.exact_shapley_values(_interaction_model, x, X_bg)
    assert phi.shape == (5,)
    fx = float(_interaction_model(x[None, :])[0])
    base = float(np.mean(_interaction_model(X_bg)))
    residual = abs(float(np.sum(phi)) - (fx - base))
    assert residual < 1e-12, f"Efficiency axiom violated: |sum(phi) - (f(x) - E[f])| = {residual}"
    assert abs(phi[2]) < 1e-12, f"Dummy feature x2 must get 0.0, got {phi[2]}"
    assert abs(phi[4]) < 1e-12, f"Dummy feature x4 must get 0.0, got {phi[4]}"


def test_shapley_symmetry_axiom(m):
    """exact_shapley_values gives identical attributions to symmetric features"""
    rng = np.random.default_rng(21)
    u = rng.normal(0.0, 1.0, size=(60, 1))
    # Symmetric background across columns 0 and 1
    X_bg = np.hstack([u, u, rng.normal(0.0, 1.0, size=(60, 1))])
    sym_fn = lambda Z: 2.0 * Z[:, 0] + 2.0 * Z[:, 1] + 5.0 * Z[:, 0] * Z[:, 1] - Z[:, 2]
    x = np.array([1.5, 1.5, 0.4], dtype=np.float64)
    phi = m.exact_shapley_values(sym_fn, x, X_bg)
    assert abs(phi[0] - phi[1]) < 1e-12, f"Symmetry violated: phi[0]={phi[0]} != phi[1]={phi[1]}"


def test_shapley_additivity_and_linear_closed_form(m):
    """exact_shapley_values satisfies Additivity and matches w_i * (x_i - E[X_i]) on linear models"""
    rng = np.random.default_rng(31)
    X_bg = rng.normal(0.0, 1.0, size=(70, 4))
    x = np.array([1.0, -0.5, 0.7, 2.0], dtype=np.float64)
    f1 = lambda Z: 2.0 * Z[:, 0] - 1.5 * Z[:, 1] + 3.0 * Z[:, 0] * Z[:, 2]
    f2 = lambda Z: -0.5 * Z[:, 0] + 4.0 * Z[:, 3] + 2.0 * Z[:, 1] * Z[:, 3]
    f_sum = lambda Z: f1(Z) + f2(Z)
    phi1 = m.exact_shapley_values(f1, x, X_bg)
    phi2 = m.exact_shapley_values(f2, x, X_bg)
    phi_sum = m.exact_shapley_values(f_sum, x, X_bg)
    assert np.allclose(phi_sum, phi1 + phi2, atol=1e-12), "Additivity axiom violated: phi(f+g) != phi(f) + phi(g)"

    w = np.array([3.0, -2.0, 0.0, 1.5])
    lin_fn = lambda Z: Z @ w + 1.0
    phi_lin = m.exact_shapley_values(lin_fn, x, X_bg)
    want_lin = w * (x - np.mean(X_bg, axis=0))
    assert np.allclose(phi_lin, want_lin, atol=1e-12), f"Linear Shapley mismatch: expected {want_lin}, got {phi_lin}"
