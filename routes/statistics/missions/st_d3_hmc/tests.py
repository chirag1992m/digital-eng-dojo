import numpy as np


def test_hamiltonian_formula(m):
    """hamiltonian returns -log_prob(q) + 0.5 * ||p||^2"""
    log_p = lambda q: -0.5 * float(np.dot(q, q))
    q = np.array([2.0, -1.0])
    p = np.array([1.0, 3.0])
    got = m.hamiltonian(q, p, log_p)
    want = 0.5 * (4.0 + 1.0) + 0.5 * (1.0 + 9.0)
    assert abs(got - want) < 1e-12, f"expected H = {want}, got {got}"


def test_leapfrog_time_reversible_and_volume_preserving(m):
    """leapfrog reverses cleanly when momentum is negated and preserves phase-space volume"""
    # Anharmonic potential U(q) = 0.5 * q0^2 + 0.25 * q0^4 + 0.5 * (q1 - q0^2)^2
    def grad_lp(q):
        q0, q1 = float(q[0]), float(q[1])
        d0 = -(q0 + q0 ** 3 - 2.0 * q0 * (q1 - q0 * q0))
        d1 = -(q1 - q0 * q0)
        return np.array([d0, d1])

    q0 = np.array([0.8, -0.4])
    p0 = np.array([-0.5, 1.1])
    q1, p1 = m.leapfrog(q0, p0, grad_lp, eps=0.05, n_steps=20)
    q_back, p_back = m.leapfrog(q1, -p1, grad_lp, eps=0.05, n_steps=20)
    assert np.allclose(q_back, q0, atol=1e-10), f"leapfrog is not time-reversible in q: {q_back} vs {q0}"
    assert np.allclose(-p_back, p0, atol=1e-10), f"leapfrog is not time-reversible in p: {-p_back} vs {p0}"

    # Finite-difference Jacobian determinant of the phase-space map (q, p) -> (q1, p1) must equal 1
    z0 = np.concatenate([q0, p0])
    J = np.zeros((4, 4))
    h = 1e-6
    for i in range(4):
        dz = np.zeros(4)
        dz[i] = h
        qp, pp = m.leapfrog(z0[:2] + dz[:2], z0[2:] + dz[2:], grad_lp, eps=0.05, n_steps=10)
        qm, pm = m.leapfrog(z0[:2] - dz[:2], z0[2:] - dz[2:], grad_lp, eps=0.05, n_steps=10)
        J[:, i] = (np.concatenate([qp, pp]) - np.concatenate([qm, pm])) / (2.0 * h)
    det_j = float(np.linalg.det(J))
    assert abs(det_j - 1.0) < 1e-5, f"symplectic leapfrog must preserve phase-space volume (det J = 1), got {det_j:.6f}"


def test_leapfrog_energy_conservation(m):
    """leapfrog keeps Hamiltonian drift tiny over many steps"""
    log_p = lambda q: -0.5 * float(q[0] ** 2 + 4.0 * q[1] ** 2)
    grad_lp = lambda q: np.array([-q[0], -4.0 * q[1]])
    q0 = np.array([1.2, -0.7])
    p0 = np.array([0.4, 0.9])
    h0 = m.hamiltonian(q0, p0, log_p)
    q1, p1 = m.leapfrog(q0, p0, grad_lp, eps=0.05, n_steps=40)
    h1 = m.hamiltonian(q1, p1, log_p)
    assert abs(h1 - h0) < 5e-3, f"Hamiltonian drifted by {abs(h1 - h0):.4e}; check half-step momentum updates"


def test_hmc_correlated_gaussian(m):
    """hmc_sample accurately samples a strongly correlated 2D Gaussian with high acceptance"""
    mu = np.array([1.5, -1.0])
    rho = 0.95
    inv_det = 1.0 / (1.0 - rho * rho)
    prec = inv_det * np.array([[1.0, -rho], [-rho, 1.0]])

    def log_p(q):
        d = q - mu
        return -0.5 * float(d @ prec @ d)

    def grad_lp(q):
        return -(prec @ (q - mu))

    samples, acc = m.hmc_sample(log_p, grad_lp, np.array([0.0, 0.0]), eps=0.14, n_leapfrog=12, n_samples=1200, burn_in=150, seed=0)
    assert samples.shape == (1200, 2)
    assert acc > 0.70, f"HMC acceptance should be high (> 0.70), got {acc:.3f}"
    est_mu = np.mean(samples, axis=0)
    est_cov = np.cov(samples.T)
    assert np.allclose(est_mu, mu, atol=0.12), f"HMC mean {est_mu} too far from {mu}"
    assert abs(est_cov[0, 1] - rho) < 0.12, f"HMC covariance {est_cov[0, 1]:.3f} too far from {rho}"
