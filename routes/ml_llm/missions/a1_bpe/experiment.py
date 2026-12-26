import math, time
from lab.bpe import TokenData, encode_fast, text
from lab.gpt import GPT
from lab.train import train, val_loss


def run(m, lab, max_vocab=1024):
    corpus = text()
    sizes = [v for v in (256, 512, 1024, 2048) if v <= max_vocab]
    lab.chart("ce", "Loss per token: the misleading view", "step", "nats per token")
    lab.chart("bpb", "Bits per byte: the comparable view", "step", "bits per byte")
    lab.chart("comp", "Compression on held-out text", "vocabulary size", "bytes per token", kind="bar")

    lab.chart("gap", "Overfitting: held-out loss minus training loss", "vocabulary size", "bits per byte", kind="bar")

    lab.status("Training your tokenizer on the first 100,000 characters", 0.02)
    t = time.time()
    merges = m.train_bpe(corpus[:100_000], max(sizes))
    lab.metric("Tokenizer training", time.time() - t, "s", f"{len(merges)} merges in plain Python")
    probe = corpus[-3000:]
    mine = m.encode(probe, merges)
    fast = encode_fast(list(probe.encode()), merges).tolist()
    assert mine == fast, "your encode() disagrees with applying the merges in training order"
    show = "ROMEO:\nWherefore should I speak of thee, my lord?"
    lab.text(f"Tokens at vocabulary {max(sizes)}", " | ".join(m.decode([i], merges).replace("\n", "\\n") for i in m.encode(show, merges)))

    ce, bpb, bpt = {}, {}, {}
    steps = lab.steps(800)
    for k, v in enumerate(sizes):
        lab.status(f"Training a language model, vocabulary {v}", k / len(sizes))
        data = TokenData(dict(list(merges.items())[: v - 256]), v, lab.device)
        bpt[v] = data.bytes_per_token
        lab.bar("comp", v, bpt[v])
        lab.seed(0)
        model = GPT(v, 256, 4, 8, 128).to(lab.device)

        def log(s, loss, _):
            lab.point("ce", f"{v}", s, loss)
            lab.point("bpb", f"{v}", s, loss / math.log(2) / bpt[v])
        train(model, data, steps, lr=2e-3, eval_every=max(1, steps // 10), on_eval=log)
        ce[v] = val_loss(model, data, batches=24)
        seen = TokenData.__new__(TokenData)
        seen.vocab, seen.train, seen.val = v, data.train, data.train
        gap = (ce[v] - val_loss(model, seen, batches=24)) / math.log(2) / bpt[v]
        lab.bar("gap", v, gap)
        bpb[v] = ce[v] / math.log(2) / bpt[v]
    for v in sizes:
        lab.metric(f"Vocabulary {v}", bpb[v], "bits per byte", f"{ce[v]:.2f} nats per token, {bpt[v]:.2f} bytes per token")
    top = max(sizes)
    lab.answer("bpt", bpt.get(1024, bpt[top]))
    lab.answer("ce", ce.get(1024, ce[top]))
    lab.goal(bpt[512] >= 1.75 and bpb[512] < bpb[256] + 0.05, f"Vocabulary 512: {bpt[512]:.2f} bytes per token, {bpb[512] - bpb[256]:+.3f} bits per byte against raw bytes.")
