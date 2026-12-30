import math
import numpy as np


def test_dcg_known_value(m):
    """dcg_at_k uses gain 2^rel - 1 and discount 1 / log2(rank + 1)"""
    want = 7.0 + 3.0 / math.log2(3) + 0.0 + 1.0 / math.log2(5)
    got = m.dcg_at_k([3, 2, 0, 1], 4)
    assert abs(got - want) < 1e-12, f"expected {want:.4f}, got {got:.4f}"
    assert abs(m.dcg_at_k([3, 2, 0, 1], 1) - 7.0) < 1e-12, "k = 1 must count only the top item"
    assert abs(m.dcg_at_k([1, 1], 10) - (1.0 + 1.0 / math.log2(3))) < 1e-12, "k may exceed the list length"


def test_ndcg_bounds_and_edge_case(m):
    """ndcg_at_k is 1 for a perfect order, lower when the best item sinks, and 1 when nothing is relevant"""
    rel = np.array([0, 3, 1, 2])
    assert abs(m.ndcg_at_k(rel, rel.astype(float), 4) - 1.0) < 1e-12
    top_wrong = m.ndcg_at_k(rel, np.array([4.0, 3.0, 1.0, 2.0]), 4)
    tail_wrong = m.ndcg_at_k(rel, np.array([2.0, 4.0, 1.0, 3.0]), 4)
    assert 0.0 < top_wrong < tail_wrong < 1.0, "a mistake at rank 1 must cost more than one near the bottom"
    assert m.ndcg_at_k([0, 0, 0], [3.0, 1.0, 2.0], 2) == 1.0


def test_mrr_first_hit(m):
    """mrr_at_k is 1 / rank of the first relevant item, and 0 past the cutoff"""
    s = np.array([5.0, 4.0, 3.0, 2.0])
    assert abs(m.mrr_at_k(np.array([0, 0, 2, 1]), s, 4) - 1.0 / 3.0) < 1e-12
    assert m.mrr_at_k(np.array([0, 0, 2, 1]), s, 2) == 0.0
    assert m.mrr_at_k(np.array([1, 0, 0, 0]), s, 3) == 1.0


def test_first_step_matches_hand_gradient(m):
    """lambdarank_fit takes the exact pairwise step from w = 0, weighted and unweighted"""
    X = np.eye(3)
    rel = np.array([0, 1, 2])
    w = m.lambdarank_fit([(X, rel)], lr=1.0, steps=1, use_delta_ndcg=False)
    assert np.allclose(w, np.array([-2.0, 0.0, 2.0]) * 0.5 / 3.0), f"RankNet: each of the 3 pairs pushes by sigmoid(0) / 3, got {w}"
    w = m.lambdarank_fit([(X, rel)], lr=1.0, steps=1, use_delta_ndcg=True, k=3)
    d = 1.0 / np.log2(np.array([2.0, 3.0, 4.0]))
    p10, p20, p21 = 1.0 * (d[0] - d[1]), 3.0 * (d[0] - d[2]), 2.0 * (d[1] - d[2])
    want = 0.5 * np.array([-p10 - p20, p10 - p21, p20 + p21]) / (p10 + p20 + p21)
    assert np.allclose(w, want), f"LambdaRank: weight pairs by |delta NDCG|; expected {np.round(want, 4)}, got {np.round(w, 4)}"


def test_lambdarank_learns_to_rank(m):
    """lambdarank_fit ranks held-out lists well above random"""
    rng = np.random.default_rng(0)
    w_true = np.array([1.5, -1.0, 0.0, 0.5])
    Q = []
    for _ in range(50):
        X = rng.normal(size=(10, 4))
        latent = X @ w_true + rng.normal(0.0, 0.4, size=10)
        Q.append((X, np.digitize(latent, [-0.5, 0.8, 2.0])))
    for flag in (True, False):
        w = m.lambdarank_fit(Q[:35], lr=0.5, steps=100, use_delta_ndcg=flag, k=5)
        score = np.mean([m.ndcg_at_k(r, X @ w, 5) for X, r in Q[35:]])
        assert score > 0.88, f"use_delta_ndcg={flag}: held-out NDCG@5 should pass 0.88, got {score:.3f}"
