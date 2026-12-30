import numpy as np
from cml_lab.utils import sigmoid


def dcg_at_k(relevances, k):
    """Discounted cumulative gain of a list already in ranked order: sum of (2^rel - 1) / log2(rank + 1), ranks 1..k."""
    # TODO 1: keep the top k, then sum (2^rel - 1) / log2(position + 2) with positions from 0
    raise NotImplementedError


def ndcg_at_k(relevances, scores, k):
    """DCG@k of the order induced by descending scores, divided by the best possible DCG@k.
    Returns 1.0 when no item is relevant.
    """
    # TODO 2: sort relevances by descending score, divide its DCG@k by the DCG@k of the ideal order
    raise NotImplementedError


def mrr_at_k(relevances, scores, k):
    """Reciprocal rank of the first item with relevance > 0 in the top k, or 0.0 if there is none."""
    # TODO 3: find the first relevant item in the top k of the score order, return 1 / its rank
    raise NotImplementedError


def lambdarank_fit(queries, lr=0.05, steps=120, use_delta_ndcg=True, k=5):
    """Fit a linear scorer s = X @ w with pairwise gradients, by full-batch gradient descent from w = 0.

    queries: list of (X, rel) with X of shape (n_docs, d) and rel integer grades.
    For every pair with rel_i > rel_j the loss is log(1 + exp(-(s_i - s_j))). When use_delta_ndcg is True,
    each pair is weighted by |change in NDCG@k if i and j swapped places in the current ranking|.
    Each query's gradient is divided by its total pair weight, then averaged over queries. Returns w.
    """
    # TODO 4: for every query, build the pair matrix rel_i > rel_j, weight it by |delta NDCG@k| if asked,
    #         normalize by its sum, push winners up and losers down by sigmoid(-(s_i - s_j)), then step w
    raise NotImplementedError
