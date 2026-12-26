import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.gpt import GPT


class TinyMTP(GPT):
    def __init__(self, m, vocab=24, dim=64, layers=2, heads=4, ctx=32, depth=1):
        super().__init__(vocab, dim, layers, heads, ctx)
        self.mtp = nn.ModuleList(m.MTPModule(dim, heads) for _ in range(depth))

    def backbone_and_logits(self, idx):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return x, self.out_head(self.final_norm(x))


def test_module_shape_and_causal(m):
    """MTPModule preserves shape and never leaks future positions"""
    mod = m.MTPModule(64, 4).eval()
    h, e = torch.randn(2, 10, 64), torch.randn(2, 10, 64)
    h2, e2 = h.clone(), e.clone()
    h2[:, -1] += 5.0
    e2[:, -1] -= 5.0
    y1, y2 = mod(h, e), mod(h2, e2)
    assert y1.shape == (2, 10, 64), f"got shape {tuple(y1.shape)}"
    assert (y1[:, :-1] - y2[:, :-1]).abs().max().item() < 1e-5, "future position leaked into earlier outputs"


def test_module_uses_both(m):
    """MTPModule depends on both h_prev and next_emb"""
    mod = m.MTPModule(64, 4).eval()
    h, e = torch.randn(2, 6, 64), torch.randn(2, 6, 64)
    dh, de = torch.randn_like(h), torch.randn_like(e)
    base = mod(h, e)
    assert (mod(h + dh, e) - base).abs().max().item() > 1e-3, "changing h_prev did not affect the output"
    assert (mod(h, e + de) - base).abs().max().item() > 1e-3, "changing next_emb did not affect the output"


def test_mtp_loss_alignment(m):
    """mtp_loss aligns each lookahead head with targets[:, k:] and averages across depths"""
    b, t, v = 3, 12, 17
    main = torch.randn(b, t, v, requires_grad=True)
    m1 = torch.randn(b, t - 1, v, requires_grad=True)
    m2 = torch.randn(b, t - 2, v, requires_grad=True)
    y = torch.randint(v, (b, t))
    got = m.mtp_loss(main, [m1, m2], y, lam=0.4)
    ref_main = F.cross_entropy(main.flatten(0, 1), y.flatten())
    ref_1 = F.cross_entropy(m1.flatten(0, 1), y[:, 1:].flatten())
    ref_2 = F.cross_entropy(m2.flatten(0, 1), y[:, 2:].flatten())
    ref = ref_main + 0.4 * 0.5 * (ref_1 + ref_2)
    assert abs(got.item() - ref.item()) < 1e-5, f"got {got.item():.5f}, expected {ref.item():.5f}"
    got.backward()
    assert main.grad is not None and m1.grad is not None and m2.grad is not None, "gradients must flow to all heads"


def test_mtp_loss_zero_lam(m):
    """lam=0 reduces to plain next-token cross-entropy"""
    main = torch.randn(2, 8, 11)
    m1 = torch.randn(2, 7, 11)
    y = torch.randint(11, (2, 8))
    got = m.mtp_loss(main, [m1], y, lam=0.0)
    ref = F.cross_entropy(main.flatten(0, 1), y.flatten())
    assert abs(got.item() - ref.item()) < 1e-5, "lam=0 should equal plain main cross-entropy"


def test_draft_exact_greedy(m):
    """mtp_step produces the exact same tokens as plain greedy decoding"""
    torch.manual_seed(0)
    net = TinyMTP(m).eval()
    prompt = torch.randint(24, (1, 6))
    # Plain greedy reference
    plain = prompt.clone()
    with torch.no_grad():
        for _ in range(14):
            _, lg = net.backbone_and_logits(plain[:, -net.ctx:])
            plain = torch.cat([plain, lg[:, -1].argmax(-1, keepdim=True)], 1)
    # Speculative MTP loop
    seq = prompt.clone()
    with torch.no_grad():
        h, lg = net.backbone_and_logits(seq)
        h_last, t1 = h[:, -1:], lg[:, -1].argmax(-1, keepdim=True)
        while seq.shape[1] - prompt.shape[1] < 14:
            emitted, h_last, t1, _ = m.mtp_step(net, seq, h_last, t1)
            seq = torch.cat([seq, emitted], 1)
    seq = seq[:, :prompt.shape[1] + 14]
    assert torch.equal(seq, plain), f"MTP decoding diverged from greedy: {seq[0, 6:].tolist()} vs {plain[0, 6:].tolist()}"
