import torch
import torch.nn.functional as F
from lab.data import Chars
from lab.gpt import GPT
from lab.train import train, sample

CAUSE = "New tokens get the wrong rotary position"


def run(m, lab, prompt=32):
    data = Chars(lab.device)
    lab.chart("gap", f"Loss on real text, by position. The prompt is the first {prompt} tokens", "position", "nats per character")
    lab.status("Training without the cache", 0.1)
    lab.seed(0)
    model = GPT(data.vocab, 192, 4, 6, 256, attn=lambda i: m.CachedRopeAttention(192, 6), pos="none").to(lab.device)
    v = train(model, data, lab.steps(600), lr=3e-3)
    lab.metric("Validation loss, no cache", v, "nats", "Looks healthy. This is the number that was reported.")

    lab.status("Decoding real text through the cache", 0.7)
    model.eval()
    x, y = data.batch("val", 256, 128, torch.Generator().manual_seed(2))
    ce = lambda z: F.cross_entropy(z.float().flatten(0, 1), y.flatten(), reduction="none").view(y.shape).mean(0)
    with torch.no_grad():
        full = ce(model(x))
        model.reset_cache()
        one = ce(torch.cat([model(x[:, :prompt], use_cache=True)] + [model(x[:, t:t + 1], use_cache=True) for t in range(prompt, 128)], 1))
        model.reset_cache()
        again = ce(torch.cat([model(x[:, :prompt], use_cache=True)] + [model(x[:, t:t + 1], use_cache=True) for t in range(prompt, 128)], 1))
    for t in range(0, 128, 4):
        lab.point("gap", "full pass", t, full[t:t + 4].mean().item())
        lab.point("gap", "with cache", t, one[t:t + 4].mean().item())
        lab.point("gap", "with cache, second chat", t, again[t:t + 4].mean().item())
    lab.metric("Decoding, full pass", full[prompt:].mean().item(), "nats")
    lab.metric("Decoding, with cache", one[prompt:].mean().item(), "nats")
    start = torch.tensor([data.encode("ROMEO:\nWhat say you to the king")], device=lab.device)
    g = lambda: torch.Generator(lab.device).manual_seed(1)
    lab.text("No cache", data.decode(sample(model, start, 150, gen=g())[0]))
    lab.text("With cache", data.decode(sample(model, start, 150, use_cache=True, gen=g())[0]))
    lab.answer("cause", CAUSE)
