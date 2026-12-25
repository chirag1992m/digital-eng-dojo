import torch


def test_temperature(m):
    """Low temperature sharpens, high temperature flattens"""
    l = torch.tensor([[2., 1., 0.]])
    assert torch.allclose(m.scale_logits(l, 1.0), l.softmax(-1)), "temperature 1 must leave the distribution alone"
    assert m.scale_logits(l, 0.5)[0, 0] > l.softmax(-1)[0, 0], "temperature 0.5 should favour the top token more. Divide the logits, do not multiply."


def test_top_p_boundary(m):
    """The token that crosses the threshold is kept"""
    got = m.top_p_filter(torch.tensor([[0.5, 0.41, 0.09]]), 0.9)
    assert (got > 0).tolist() == [[True, True, False]], f"top_p 0.9 on [0.50, 0.41, 0.09] keeps the first two (0.50 alone is not enough), got {got.tolist()}"


def test_top_p_order(m):
    """Kept tokens stay in their original places"""
    p = torch.tensor([[0.05, 0.6, 0.05, 0.3], [0.3, 0.05, 0.6, 0.05]])
    got = m.top_p_filter(p, 0.8)
    want = torch.tensor([[0, 2 / 3, 0, 1 / 3], [1 / 3, 0, 2 / 3, 0]])
    assert torch.allclose(got, want, atol=1e-5), f"expected {want.tolist()}, got {got.tolist()}. Did you scatter back with sorted_idx and renormalise?"


def test_top_p_limits(m):
    """top_p 0 keeps one token, top_p 1 keeps all"""
    p = torch.rand(4, 9).softmax(-1)
    a = m.top_p_filter(p, 0.0)
    assert torch.isfinite(a).all() and ((a > 0).sum(1) == 1).all(), "at least one token must survive, or you divide by zero"
    assert torch.allclose(m.top_p_filter(p, 1.0), p, atol=1e-5), "top_p 1 should change nothing"


def test_vote(m):
    """Majority vote ignores failed parses"""
    assert m.majority_vote([None, None, None, 7, 12, 7]) == 7, "None is not a candidate"
    assert m.majority_vote([5, 9, 9, 5]) == 5, "ties go to the first answer seen"
    assert m.majority_vote([None, None]) is None, "no parsable answer: return None"
