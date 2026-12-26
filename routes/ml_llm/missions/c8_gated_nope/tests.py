import torch


def test_nope_cadence(m):
    """is_nope_layer places one NoPE layer after every rope_per_nope RoPE layers"""
    got3 = [m.is_nope_layer(i, 3) for i in range(8)]
    assert got3 == [False, False, False, True, False, False, False, True], f"3:1 cadence gave {got3}"
    got1 = [m.is_nope_layer(i, 1) for i in range(6)]
    assert got1 == [False, True, False, True, False, True], f"1:1 cadence gave {got1}"


def test_shape_and_causal(m):
    """All four (use_rope, gated) combinations keep shape and stay causal"""
    x = torch.randn(2, 12, 64)
    x2 = x.clone()
    x2[:, -1] += 10.0
    for use_rope in (True, False):
        for gated in (True, False):
            att = m.GatedAttention(64, 64, 4, use_rope=use_rope, gated=gated).eval()
            y1, y2 = att(x), att(x2)
            assert y1.shape == (2, 12, 64), f"wrong shape {tuple(y1.shape)}"
            diff = (y1[:, :-1] - y2[:, :-1]).abs().max().item()
            assert diff < 1e-5, f"future token leaked ({diff:.4f}) for rope={use_rope}, gated={gated}"


def test_gate_closes(m):
    """A closed gate silences the attention output before out_proj"""
    att = m.GatedAttention(64, 64, 4, use_rope=True, gated=True).eval()
    assert att.W_gate is not None, "self.W_gate should be an nn.Linear when gated=True"
    with torch.no_grad():
        att.W_gate.weight.zero_()
        att.W_gate.bias.fill_(-30.0)
    y = att(torch.randn(2, 8, 64))
    assert y.abs().max().item() < 1e-5, "output should vanish when sigmoid(W_gate(x)) is ~0"


def test_gate_formula(m):
    """Output gate multiplies context by sigmoid(W_gate(x)) before out_proj"""
    att = m.GatedAttention(64, 64, 4, use_rope=False, gated=True).eval()
    x = torch.randn(2, 8, 64)
    y = att(x)
    b, t, d = x.shape
    split = lambda z: z.view(b, t, 4, 16).transpose(1, 2)
    q, k, v = split(att.W_query(x)), split(att.W_key(x)), split(att.W_value(x))
    s = (q @ k.transpose(2, 3)) / 4.0
    s = s.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), -torch.inf)
    ctx = (torch.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
    ref = att.out_proj(ctx * torch.sigmoid(att.W_gate(x)))
    assert (y - ref).abs().max().item() < 1e-4, "gated output does not match out_proj(context * sigmoid(W_gate(x)))"


def test_rope_toggle(m):
    """use_rope=True rotates Q and K; use_rope=False leaves them unrotated"""
    torch.manual_seed(0)
    a = m.GatedAttention(64, 64, 4, use_rope=True, gated=False).eval()
    b = m.GatedAttention(64, 64, 4, use_rope=False, gated=False).eval()
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 10, 64)
    ya, yb = a(x), b(x)
    assert (ya[:, 1:] - yb[:, 1:]).abs().max().item() > 1e-2, "use_rope=True and use_rope=False produced identical outputs"
    assert (ya[:, 0] - yb[:, 0]).abs().max().item() < 1e-5, "at position 0, RoPE rotates by 0 radians so outputs must match"
