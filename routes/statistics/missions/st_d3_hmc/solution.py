import math
import numpy as np


def leapfrog(q, p, grad_log_prob, eps, n_steps):
    """Symplectic leapfrog integrator for H(q, p) = -log_prob(q) + 0.5 * dot(p, p).

    Performs half-step momentum, then alternates full-step position and full-step
    momentum for `n_steps`, ending with a final half-step momentum.
    Returns (q_new, p_new) without mutating inputs.
    """
    q = np.asarray(q, dtype=np.float64).copy()
    p = np.asarray(p, dtype=np.float64).copy()
    p = p + 0.5 * eps * np.asarray(grad_log_prob(q), dtype=np.float64)
    for i in range(n_steps):
        q = q + eps * p
        if i < n_steps - 1:
            p = p + eps * np.asarray(grad_log_prob(q), dtype=np.float64)
    p = p + 0.5 * eps * np.asarray(grad_log_prob(q), dtype=np.float64)
    return q, p


def hamiltonian(q, p, log_prob):
    """Total energy H(q, p) = U(q) + K(p) = -log_prob(q) + 0.5 * dot(p, p)."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(-float(log_prob(q)) + 0.5 * float(np.dot(p, p)))


def hmc_sample(log_prob, grad_log_prob, init, eps, n_leapfrog, n_samples, burn_in=100, seed=0):
    """Hamiltonian Monte Carlo sampler with unit-mass Gaussian momentum.

    Each step draws p ~ N(0, I), integrates `n_leapfrog` steps of size `eps`,
    and performs a Metropolis accept/reject check on `H_cur - H_prop`.
    Returns (samples, accept_rate) over the `n_samples` post-burn-in draws.
    """
    rng = np.random.default_rng(seed)
    q = np.asarray(init, dtype=np.float64).copy()
    d = q.shape[0]
    samples = np.empty((n_samples, d), dtype=np.float64)
    accepts = 0

    for t in range(burn_in + n_samples):
        p = rng.normal(0.0, 1.0, size=d)
        h_cur = hamiltonian(q, p, log_prob)
        q_prop, p_prop = leapfrog(q, p, grad_log_prob, eps, n_leapfrog)
        p_prop = -p_prop
        h_prop = hamiltonian(q_prop, p_prop, log_prob)
        log_alpha = h_cur - h_prop
        if math.isfinite(h_prop) and (log_alpha >= 0.0 or math.log(max(rng.random(), 1e-300)) < log_alpha):
            q = q_prop
            if t >= burn_in:
                accepts += 1
        if t >= burn_in:
            samples[t - burn_in] = q

    return samples, float(accepts / max(1, n_samples))
