import numpy as np


def nmf_fit(V, rank, steps=150, eps=1e-9, seed=0):
    """Non-negative factors V (n, d) ~ W (n, rank) @ H (rank, d) by Lee & Seung multiplicative updates.

    Start from uniform(0.1, 1) random factors. Each step updates H, then W. Returns (W, H, errors),
    where errors has the Frobenius norm ||V - W H|| after every step and never increases.
    """
    # TODO 1: random positive W and H, then alternate the two multiplicative updates (H first)
    #         and record ||V - W H|| after each step
    raise NotImplementedError


def biased_mf_als(ratings, n_users, n_items, rank=6, reg=2.0, steps=20, seed=0):
    """Matrix factorization with biases: r_ui ~ mu + b_u[u] + b_i[i] + P[u] @ Q[i].

    ratings: (user, item, value) integer/float arrays of equal length, observed entries only.
    Minimizes squared error + reg * (b_u^2 + b_i^2 + |P|^2 + |Q|^2) by alternating exact ridge
    solves: for each user solve for (b_u, P[u]) with items fixed, then for each item (b_i, Q[i]).
    Users or items without ratings keep zeros. Returns (mu, b_u, b_i, P, Q).
    """
    # TODO 2: mu = mean rating, Q = small random (scale 0.1), the rest zeros; then each step solve a ridge
    #         regression per user for (bias, factors) with items fixed, and per item with users fixed
    raise NotImplementedError
