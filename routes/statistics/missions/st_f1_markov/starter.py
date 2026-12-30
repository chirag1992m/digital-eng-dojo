"""Markov chains: stationary distribution, total variation, spectral gap, and expected hitting times."""
import numpy as np


def stationary_distribution(P, tol=1e-12, max_iter=10000):
    """Return the stationary row vector pi (shape (n,)) satisfying pi @ P == pi and sum(pi) == 1."""
    P = np.asarray(P, dtype=np.float64)
    # TODO 1: compute the invariant distribution via (lazy) power iteration or a linear solve.
    raise NotImplementedError


def total_variation(p, q):
    """Return the total variation distance 0.5 * sum(|p - q|) between two discrete distributions."""
    # TODO 2: compute 0.5 * sum(|p - q|) as a float.
    raise NotImplementedError


def spectral_gap(P):
    """Return the absolute spectral gap 1 - |lambda_2| of row-stochastic transition matrix P."""
    # TODO 3: compute eigenvalues of P, sort their magnitudes descending, and return 1 - |lambda_2|.
    raise NotImplementedError


def expected_hitting_times(P, target_states):
    """Return array h of shape (n,) where h[i] is the expected steps from state i to hit target_states.

    Target states have h[i] = 0.0. For transient states T, solve (I - Q) h_T = 1 where Q = P[T, T].
    """
    # TODO 4: extract transient indices T, build Q = P[np.ix_(T, T)], and solve (I - Q) h_T = 1.
    raise NotImplementedError
