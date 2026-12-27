import numpy as np
from cml_lab.utils import pairwise_sq_dists


def classical_mds(D_sq, n_components=2):
    """Coordinates whose Euclidean distances best match the squared distances D_sq (n, n).

    Double-center to recover the Gram matrix, then scale its top eigenvectors by sqrt(eigenvalue).
    Returns (n, n_components), strongest axis first.
    """
    D_sq = np.asarray(D_sq, dtype=np.float64)
    n = len(D_sq)
    H = np.eye(n) - np.ones((n, n)) / n
    G = -0.5 * H @ D_sq @ H
    eig, V = np.linalg.eigh(G)
    top = np.argsort(eig)[::-1][:n_components]
    return V[:, top] * np.sqrt(np.maximum(eig[top], 0.0))


def conditional_affinities(D_sq, perplexity=15.0):
    """Symmetric t-SNE affinities P (n, n) with zero diagonal and total sum 1.

    For every row i, bisect the precision beta_i until p_{j|i} ~ exp(-beta_i * D_sq[i, j]), j != i,
    has Shannon entropy log2(perplexity) bits. Then return (P_cond + P_cond.T) / (2n).
    """
    D_sq = np.asarray(D_sq, dtype=np.float64)
    n = len(D_sq)
    target = np.log2(perplexity)
    P = np.zeros((n, n))
    for i in range(n):
        d = np.delete(D_sq[i], i)
        d = d - np.min(d)
        lo, hi, beta = 0.0, np.inf, 1.0
        for _ in range(60):
            p = np.exp(-beta * d)
            p /= np.sum(p)
            entropy = -np.sum(p * np.log2(p + 1e-300))
            if abs(entropy - target) < 1e-6:
                break
            if entropy > target:
                lo = beta
                beta = 2.0 * beta if np.isinf(hi) else 0.5 * (lo + hi)
            else:
                hi = beta
                beta = 0.5 * (lo + hi)
        P[i, np.arange(n) != i] = p
    return (P + P.T) / (2.0 * n)


def tsne_fit(X, n_components=2, perplexity=15.0, steps=300, lr=80.0, seed=0):
    """Embed X by gradient descent on KL(P || Q), with q_ij ~ 1 / (1 + ||y_i - y_j||^2).

    Start from N(0, 1e-4^2) noise. For the first 60 steps multiply P by 4 (early exaggeration)
    and use momentum 0.5, afterwards momentum 0.8. Returns (Y, kl) with kl the final divergence.
    """
    P = np.maximum(conditional_affinities(pairwise_sq_dists(np.asarray(X, dtype=np.float64)), perplexity), 1e-12)
    n = len(P)
    rng = np.random.default_rng(seed)
    Y = rng.normal(0.0, 1e-4, size=(n, n_components))
    step = np.zeros_like(Y)
    for t in range(int(steps)):
        num = 1.0 / (1.0 + pairwise_sq_dists(Y))
        np.fill_diagonal(num, 0.0)
        Q = np.maximum(num / np.sum(num), 1e-12)
        pull = 4.0 if t < 60 else 1.0
        F = (pull * P - Q) * num
        grad = 4.0 * (np.sum(F, axis=1)[:, None] * Y - F @ Y)
        step = (0.5 if t < 60 else 0.8) * step - lr * grad
        Y = Y + step
        Y = Y - np.mean(Y, axis=0)
    num = 1.0 / (1.0 + pairwise_sq_dists(Y))
    np.fill_diagonal(num, 0.0)
    Q = np.maximum(num / np.sum(num), 1e-12)
    return Y, float(np.sum(P * np.log(P / Q)))
