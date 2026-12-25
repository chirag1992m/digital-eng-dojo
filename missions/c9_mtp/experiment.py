import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.data import Chars
from lab.gpt import GPT
from lab.train import autocast, train, val_loss


class MTPModel(GPT):
    def __init__(self, m, vocab, dim=192, layers=4, heads=6, ctx=128, depth=1):
        super().__init__(vocab, dim, layers, heads, ctx)
        self.mtp = nn.ModuleList(m.MTPModule(dim, heads) for _ in range(depth))

    def backbone_and_logits(self, idx):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return x, self.out_head(self.final_norm(x))

    def forward_mtp(self, x, y):
        h, main_logits = self.backbone_and_logits(x)
        extras, t = [], x.shape[1]
        for k, head in enumerate(self.mtp):
            h = head(h[:, :-1], self.tok_emb(y[:, k:t - 1]))
            extras.append(self.out_head(self.final_norm(h)))
        return main_logits, extras


@torch.no_grad()
def eval_depths(model, data, batches=12):
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(1234)
    totals = [0.0] * (1 + len(model.mtp))
    with autocast(data.val.device.type):
        for _ in range(batches):
            x, y = data.batch("val", 64, 128, g)
            main, extras = model.forward_mtp(x, y)
            totals[0] += F.cross_entropy(main.float().flatten(0, 1), y.flatten()).item()
            for k, lg in enumerate(extras, start=1):
                totals[k] += F.cross_entropy(lg.float().flatten(0, 1), y[:, k:].flatten()).item()
    model.train(was)
    return [v / batches for v in totals]


@torch.no_grad()
def benchmark_mtp(m, model, data, n_prompts=12, gen_len=32):
    model.eval()
    accepted = rounds = exact = 0
    sample_txt = ""
    for p in range(n_prompts):
        off = 500 + p * 80
        prompt = data.val[None, off:off + 24]
        plain = prompt.clone()
        for _ in range(gen_len):
            _, lg = model.backbone_and_logits(plain[:, -model.ctx:])
            plain = torch.cat([plain, lg[:, -1].argmax(-1, keepdim=True)], 1)
        seq = prompt.clone()
        h, lg = model.backbone_and_logits(seq)
        h_last, t1 = h[:, -1:], lg[:, -1].argmax(-1, keepdim=True)
        while seq.shape[1] - prompt.shape[1] < gen_len:
            emitted, h_last, t1, ok = m.mtp_step(model, seq, h_last, t1)
            seq = torch.cat([seq, emitted], 1)
            rounds += 1
            accepted += int(ok)
        seq = seq[:, :prompt.shape[1] + gen_len]
        exact += int(torch.equal(seq, plain))
        if p == 0:
            sample_txt = data.decode(seq[0])
    return accepted / max(1, rounds), exact == n_prompts, sample_txt


def run(m, lab, lam=0.3, depth=1):
    data, steps = Chars(lab.device), lab.steps(700)
    lab.chart("val", "Main head validation loss", "step", "nats per character")
    lab.chart("depth", "Held-out loss by prediction offset", "lookahead", "nats per character", kind="bar")

    lab.status("Training baseline (next-token prediction only)", 0.0)
    lab.seed(0)
    ntp = GPT(data.vocab, 192, 4, 6, 128).to(lab.device)
    v_ntp = train(ntp, data, steps, lr=3e-3, bs=64, ctx=128, eval_every=max(1, steps // 10),
                  on_eval=lambda s, l, t: lab.point("val", "Next-token only", s, l))
    lab.metric("Next-token only", v_ntp, "nats", f"{ntp.n_params() / 1e6:.2f}M params")

    lab.status(f"Training with {depth} MTP head{'s' if depth > 1 else ''} (lambda={lam})", 0.45)
    lab.seed(0)
    mtp = MTPModel(m, data.vocab, 192, 4, 6, 128, depth=depth).to(lab.device)
    v_mtp = train(mtp, data, steps, lr=3e-3, bs=64, ctx=128, eval_every=max(1, steps // 10),
                  loss_fn=lambda net, x, y: m.mtp_loss(*net.forward_mtp(x, y), y, lam=lam),
                  on_eval=lambda s, l, t: lab.point("val", f"NTP + MTP (λ={lam})", s, l))
    losses = eval_depths(mtp, data)
    for k, lv in enumerate(losses, start=1):
        lab.bar("depth", f"t + {k}", lv)

    lab.status("Measuring built-in speculative drafting with your mtp_step", 0.9)
    acc_rate, exact, sample_txt = benchmark_mtp(m, mtp, data)
    tok_per_pass = 1.0 + acc_rate
    lab.metric(f"NTP + MTP (λ={lam})", v_mtp, "nats", f"{mtp.n_params() / 1e6:.2f}M params ({v_mtp - v_ntp:+.3f} vs NTP)")
    lab.metric("MTP draft acceptance", 100 * acc_rate, "%", f"{tok_per_pass:.2f} tokens per backbone pass")
    lab.metric("Matches greedy decoding", "yes" if exact else "NO", "", "checked over 12 held-out prompts")
    lab.text("Greedy sample written with your MTP drafter", sample_txt)

    lab.answer("accept", 100 * acc_rate)
    lab.answer("gap", v_mtp - v_ntp)
    lab.goal(exact and tok_per_pass >= 1.35, f"Exact match: {'yes' if exact else 'no'}, {tok_per_pass:.2f} tokens per backbone pass (target 1.35).")
