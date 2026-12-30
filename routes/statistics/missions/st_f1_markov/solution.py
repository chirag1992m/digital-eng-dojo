"""Markov chains: stationary distribution, total variation, spectral gap, and expected hitting times."""
import numpy as np


def stationary_distribution(P, tol=1e-12, max_iter=10000):
    """Return the stationary row vector pi (shape (n,)) satisfying pi @ P == pi and sum(pi) == 1."""
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    P_lazy = 0.5 * (np.eye(n) + P)
    pi = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        pi_next = pi @ P_lazy
        pi_next /= np.sum(pi_next)
        if np.sum(np.abs(pi_next @ P - pi_next)) < tol:
            return pi_next
        pi = pi_next
    return pi


def total_variation(p, q):
    """Return the total variation distance 0.5 * sum(|p - q|) between two discrete distributions."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.sum(np.abs(p - q)))


def spectral_gap(P):
    """Return the absolute spectral gap 1 - |lambda_2| of row-stochastic transition matrix P."""
    P = np.asarray(P, dtype=np.float64)
    if P.shape[0] < 2:
        return 1.0
    mags = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    return float(1.0 - mags[1])


def expected_hitting_times(P, target_states):
    """Return array h of shape (n,) where h[i] is the expected steps from state i to hit target_states.

    Target states have h[i] = 0.0. For transient states T, solve (I - Q) h_T = 1 where Q = P[T, T].
    """
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    targets = set(int(s) for s in target_states)
    transient = [i for i in range(n) if i not in targets]
    h = np.zeros(n, dtype=np.float64)
    if not transient:
        return h
    Q = P[np.ix_(transient, transient)]
    A = np.eye(len(transient)) - Q
    h[transient] = np.linalg.solve(A, np.ones(len(transient), dtype=np.float64))
    return h
