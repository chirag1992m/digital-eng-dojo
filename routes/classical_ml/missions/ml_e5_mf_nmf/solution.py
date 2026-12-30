import numpy as np


def nmf_fit(V, rank, steps=150, eps=1e-9, seed=0):
    """Non-negative factors V (n, d) ~ W (n, rank) @ H (rank, d) by Lee & Seung multiplicative updates.

    Start from uniform(0.1, 1) random factors. Each step updates H, then W. Returns (W, H, errors),
    where errors has the Frobenius norm ||V - W H|| after every step and never increases.
    """
    V = np.asarray(V, dtype=np.float64)
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.1, 1.0, size=(V.shape[0], rank))
    H = rng.uniform(0.1, 1.0, size=(rank, V.shape[1]))
    errors = []
    for _ in range(int(steps)):
        H = H * (W.T @ V) / (W.T @ W @ H + eps)
        W = W * (V @ H.T) / (W @ H @ H.T + eps)
        errors.append(float(np.linalg.norm(V - W @ H)))
    return W, H, np.array(errors)


def biased_mf_als(ratings, n_users, n_items, rank=6, reg=2.0, steps=20, seed=0):
    """Matrix factorization with biases: r_ui ~ mu + b_u[u] + b_i[i] + P[u] @ Q[i].

    ratings: (user, item, value) integer/float arrays of equal length, observed entries only.
    Minimizes squared error + reg * (b_u^2 + b_i^2 + |P|^2 + |Q|^2) by alternating exact ridge
    solves: for each user solve for (b_u, P[u]) with items fixed, then for each item (b_i, Q[i]).
    Users or items without ratings keep zeros. Returns (mu, b_u, b_i, P, Q).
    """
    u, i, r = (np.asarray(a) for a in ratings)
    r = r.astype(np.float64)
    mu = float(np.mean(r))
    rng = np.random.default_rng(seed)
    P = np.zeros((n_users, rank))
    Q = rng.normal(0.0, 0.1, size=(n_items, rank))
    b_u, b_i = np.zeros(n_users), np.zeros(n_items)

    def solve_side(owner, other, bias, factors, other_bias, other_factors):
        for k in range(len(bias)):
            rows = np.where(owner == k)[0]
            if len(rows) == 0:
                bias[k], factors[k] = 0.0, 0.0
                continue
            A = np.column_stack([np.ones(len(rows)), other_factors[other[rows]]])
            target = r[rows] - mu - other_bias[other[rows]]
            sol = np.linalg.solve(A.T @ A + reg * np.eye(rank + 1), A.T @ target)
            bias[k], factors[k] = sol[0], sol[1:]

    for _ in range(int(steps)):
        solve_side(u, i, b_u, P, b_i, Q)
        solve_side(i, u, b_i, Q, b_u, P)
    return mu, b_u, b_i, P, Q
