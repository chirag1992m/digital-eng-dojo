import numpy as np
from cml_lab.utils import pairwise_sq_dists


def classical_mds(D_sq, n_components=2):
    """Coordinates whose Euclidean distances best match the squared distances D_sq (n, n).

    Double-center to recover the Gram matrix, then scale its top eigenvectors by sqrt(eigenvalue).
    Returns (n, n_components), strongest axis first.
    """
    # TODO 1: G = -0.5 * H @ D_sq @ H with H = I - 1/n, then top eigenvectors times sqrt(eigenvalue)
    raise NotImplementedError


def conditional_affinities(D_sq, perplexity=15.0):
    """Symmetric t-SNE affinities P (n, n) with zero diagonal and total sum 1.

    For every row i, bisect the precision beta_i until p_{j|i} ~ exp(-beta_i * D_sq[i, j]), j != i,
    has Shannon entropy log2(perplexity) bits. Then return (P_cond + P_cond.T) / (2n).
    """
    # TODO 2: for each row, bisect beta until the entropy equals log2(perplexity),
    #         fill row i of P, then symmetrize and divide by 2n
    raise NotImplementedError


def tsne_fit(X, n_components=2, perplexity=15.0, steps=300, lr=80.0, seed=0):
    """Embed X by gradient descent on KL(P || Q), with q_ij ~ 1 / (1 + ||y_i - y_j||^2).

    Start from N(0, 1e-4^2) noise. For the first 60 steps multiply P by 4 (early exaggeration)
    and use momentum 0.5, afterwards momentum 0.8. Returns (Y, kl) with kl the final divergence.
    """
    # TODO 3: compute P, start from tiny random Y, then loop: heavy-tailed Q, gradient
    #         4 * sum_j (p_ij - q_ij) * num_ij * (y_i - y_j), momentum step, re-center
    raise NotImplementedError
