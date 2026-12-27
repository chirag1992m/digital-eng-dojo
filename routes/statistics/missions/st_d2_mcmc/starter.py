import math
import numpy as np


def metropolis_hastings(log_prob, init, step_size, n_steps, burn_in=0, seed=0):
    """Symmetric Gaussian random-walk Metropolis-Hastings in log-space.

    Args:
        log_prob: callable taking a 1D ndarray of shape (d,) and returning log density (float).
        init: 1D array-like initial state of shape (d,).
        step_size: isotropic Gaussian proposal standard deviation (> 0).
        n_steps: number of post-burn-in draws to record.
        burn_in: number of initial steps to discard.
        seed: RNG seed for np.random.default_rng.

    Returns:
        (samples, accept_rate): samples has shape (n_steps, d); accept_rate is the
        fraction of accepted proposals over the recorded n_steps iterations.
    """
    # TODO 1: run burn_in + n_steps iterations of random-walk MH in log-space
    raise NotImplementedError


def effective_sample_size(chain):
    """Estimate Effective Sample Size (ESS) of a 1D chain via Geyer's initial positive sequence.

    Uses autocorrelation rho_k and sums consecutive pairs P_m = rho[2m] + rho[2m+1]
    while P_m > 0, giving integrated autocorrelation time tau = -1 + 2 * sum(P_m)
    and ESS = N / tau (clamped to [1, N]).
    """
    # TODO 2: compute FFT autocorrelation and Geyer initial positive sequence ESS
    raise NotImplementedError


def split_rhat(chains):
    """Gelman-Rubin split-R-hat across M >= 2 chains of shape (M, N).

    Splits each chain into two equal halves of length n = N // 2 (giving 2M half-chains),
    computes between-chain variance B and within-chain variance W, and returns
    sqrt(((n - 1) / n * W + B / n) / W).
    """
    # TODO 3: split chains in half and compute Gelman-Rubin split-R-hat
    raise NotImplementedError
