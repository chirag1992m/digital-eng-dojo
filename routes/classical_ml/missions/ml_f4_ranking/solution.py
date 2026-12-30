import numpy as np
from cml_lab.utils import sigmoid


def dcg_at_k(relevances, k):
    """Discounted cumulative gain of a list already in ranked order: sum of (2^rel - 1) / log2(rank + 1), ranks 1..k."""
    rel = np.asarray(relevances, dtype=np.float64)[: int(k)]
    discounts = 1.0 / np.log2(np.arange(len(rel)) + 2.0)
    return float(np.sum((2.0**rel - 1.0) * discounts))


def ndcg_at_k(relevances, scores, k):
    """DCG@k of the order induced by descending scores, divided by the best possible DCG@k.
    Returns 1.0 when no item is relevant.
    """
    rel = np.asarray(relevances, dtype=np.float64)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    ideal = dcg_at_k(np.sort(rel)[::-1], k)
    if ideal == 0.0:
        return 1.0
    return dcg_at_k(rel[order], k) / ideal


def mrr_at_k(relevances, scores, k):
    """Reciprocal rank of the first item with relevance > 0 in the top k, or 0.0 if there is none."""
    rel = np.asarray(relevances)
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    hits = np.flatnonzero(rel[order][: int(k)] > 0)
    return 1.0 / (int(hits[0]) + 1.0) if len(hits) else 0.0


def lambdarank_fit(queries, lr=0.05, steps=120, use_delta_ndcg=True, k=5):
    """Fit a linear scorer s = X @ w with pairwise gradients, by full-batch gradient descent from w = 0.

    queries: list of (X, rel) with X of shape (n_docs, d) and rel integer grades.
    For every pair with rel_i > rel_j the loss is log(1 + exp(-(s_i - s_j))). When use_delta_ndcg is True,
    each pair is weighted by |change in NDCG@k if i and j swapped places in the current ranking|.
    Each query's gradient is divided by its total pair weight, then averaged over queries. Returns w.
    """
    w = np.zeros(queries[0][0].shape[1])
    for _ in range(int(steps)):
        grad = np.zeros_like(w)
        for X, rel in queries:
            s = X @ w
            better = rel[:, None] > rel[None, :]
            if not np.any(better):
                continue
            pair = better.astype(np.float64)
            if use_delta_ndcg:
                rank = np.empty(len(s), dtype=np.int64)
                rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
                disc = np.where(rank < k, 1.0 / np.log2(rank + 2.0), 0.0)
                gain = 2.0 ** rel - 1.0
                delta = np.abs((gain[:, None] - gain[None, :]) * (disc[:, None] - disc[None, :]))
                pair = pair * delta / dcg_at_k(np.sort(rel)[::-1], k)
            total = float(np.sum(pair))
            if total == 0.0:
                continue
            push = pair * sigmoid(-(s[:, None] - s[None, :])) / total
            lam = np.sum(push, axis=1) - np.sum(push, axis=0)
            grad -= X.T @ lam
        w -= lr * grad / len(queries)
    return w
