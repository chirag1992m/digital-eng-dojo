import math
import numpy as np


def leapfrog(q, p, grad_log_prob, eps, n_steps):
    """Symplectic leapfrog integrator for H(q, p) = -log_prob(q) + 0.5 * dot(p, p).

    Performs half-step momentum, then alternates full-step position and full-step
    momentum for `n_steps`, ending with a final half-step momentum.
    Returns (q_new, p_new) without mutating inputs.
    """
    # TODO 1: implement symplectic half-step / full-step / half-step leapfrog
    raise NotImplementedError


def hamiltonian(q, p, log_prob):
    """Total energy H(q, p) = U(q) + K(p) = -log_prob(q) + 0.5 * dot(p, p)."""
    # TODO 2: return potential energy (-log_prob) plus kinetic energy (0.5 * p . p)
    raise NotImplementedError


def hmc_sample(log_prob, grad_log_prob, init, eps, n_leapfrog, n_samples, burn_in=100, seed=0):
    """Hamiltonian Monte Carlo sampler with unit-mass Gaussian momentum.

    Each step draws p ~ N(0, I), integrates `n_leapfrog` steps of size `eps`,
    and performs a Metropolis accept/reject check on `H_cur - H_prop`.
    Returns (samples, accept_rate) over the `n_samples` post-burn-in draws.
    """
    # TODO 3: implement HMC loop with momentum resampling and energy Metropolis check
    raise NotImplementedError
