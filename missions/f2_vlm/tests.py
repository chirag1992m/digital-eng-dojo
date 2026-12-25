import torch

IMG = 9


def test_projector(m):
    """The projector changes the width and is not linear"""
    p = m.Projector(6, 10)
    x = torch.randn(2, 4, 6)
    assert p(x).shape == (2, 4, 10), f"expected (2, 4, 10), got {tuple(p(x).shape)}"
    bend = (p(x) + p(-x) - 2 * p(torch.zeros_like(x))).abs().max()
    assert bend > 1e-4, "this is a linear map. Put a GELU between the two layers."


def data():
    ids = torch.tensor([[1, IMG, IMG, 2, 3], [IMG, 4, 5, IMG, 6]])
    return ids, torch.zeros(2, 5, 3), torch.arange(1, 13).float().view(2, 2, 3)


def test_merge(m):
    """Image vectors land on the placeholders, in order, in the right row"""
    ids, w, v = data()
    out = m.merge(w, v, ids, IMG)
    assert torch.equal(out[0, 1:3], v[0]), "row 0: positions 1 and 2 should hold its two image vectors in order"
    assert torch.equal(out[1, [0, 3]], v[1]), "row 1: positions 0 and 3 should hold its image vectors. Placeholders need not be neighbours."
    assert out[0, [0, 3, 4]].abs().sum() == 0, "word positions must keep their word vectors"


def test_pure(m):
    """merge leaves its input alone and lets gradients through"""
    ids, w, v = data()
    v.requires_grad_()
    out = m.merge(w, v, ids, IMG)
    assert w.abs().sum() == 0, "word_vectors was changed in place"
    out.sum().backward()
    assert v.grad is not None and (v.grad == 1).all(), "the projector gets no gradient through merge"


def test_mismatch(m):
    """Wrong number of placeholders raises an error"""
    ids, w, v = data()
    ids[0, 1], ids[1, 1] = 1, IMG      # 1 and 3 placeholders: the total still fits
    try:
        m.merge(w, v, ids, IMG)
    except NotImplementedError:
        raise
    except Exception:
        return
    raise AssertionError("row 0 has 1 placeholder, row 1 has 3, and 2 vectors each. The total fits, so image parts moved to another row silently. Check per row.")


def test_targets(m):
    """Only the answer is scored"""
    ids = torch.tensor([[IMG, IMG, 1, 2, 7, 8]])
    got = m.answer_targets(ids, 4).tolist()
    assert got == [[-100, -100, -100, 7, 8]], f"answer starts at position 4: expected [-100, -100, -100, 7, 8], got {got[0]}"
    assert ids[0, 1] == IMG, "ids was changed in place"
