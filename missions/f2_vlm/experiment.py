import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.beyond import ANSWER0, Encoder, IMAGE, SCENE_VOCAB, fit, scene_word, scenes
from lab.gpt import GPT
from lab.train import autocast

N = 16  # image tokens


class Eyes(nn.Module):
    """A small vision encoder: 32 x 32 pixels -> 16 vectors. Trained on its own, then frozen."""

    def __init__(self, dim):
        super().__init__()
        self.cut = nn.Conv2d(3, dim, 8, stride=8)
        self.pos = nn.Parameter(torch.randn(1, N, dim) * 0.02)
        self.enc = Encoder(dim, 2, 4)

    def forward(self, x):
        return self.enc(self.cut(x).flatten(2).transpose(1, 2) + self.pos)


def speak(lm, h):
    """The language model, entered after its embedding table."""
    h = h + lm.pos_emb(torch.arange(h.shape[1], device=h.device))
    for b in lm.blocks:
        h = b(h)
    return lm.out_head(lm.final_norm(h))


def run(m, lab, tune="projector"):
    d, vd, td = lab.device, 96, 128
    lab.chart("acc", "Questions about pictures", "training step", "accuracy, %", ref={"y": 25, "label": "guessing"})
    lab.seed(0)

    lab.status("The language model learns to answer from boards written in words", 0.0)
    lm = GPT(SCENE_VOCAB, td, 3, 4, N + 2).to(d)

    def text(s):
        _, w, q, a = scenes(256, d)
        return F.cross_entropy(lm(torch.cat([w, q[:, None]], 1))[:, -1].float(), a)
    fit(lm.parameters(), text, lab.steps(1500), d, lr=1e-3)

    lab.status("The vision encoder learns to see, with its own labels", 0.25)
    eyes = Eyes(vd).to(d)
    probe = nn.Linear(vd, 3 * 17).to(d)          # 17 classes per cell; it never meets the words

    def look(s):
        x, w, _, _ = scenes(256, d)
        return F.cross_entropy(probe(eyes(x))[..., :17].float().flatten(0, 1), w.flatten())
    fit([*eyes.parameters(), *probe.parameters()], look, lab.steps(1200), d, lr=1e-3)
    for p in [*eyes.parameters(), *lm.parameters()]:
        p.requires_grad = False

    def ids_of(q, a):
        return torch.cat([torch.full((len(q), N), IMAGE, device=d), q[:, None], a[:, None]], 1)

    def forward(proj, x, ids):
        h = m.merge(lm.tok_emb(ids), proj(eyes(x)), ids, IMAGE)
        return speak(lm, h[:, :-1])

    @torch.no_grad()
    def score(proj, blind=False):
        x, _, q, a = scenes(4000, d)
        if blind:
            x = x[torch.randperm(len(x), device=d)]
        with autocast(d):
            return 100 * (forward(proj, x, ids_of(q, a))[:, -1].argmax(-1) == a).float().mean().item()

    with torch.no_grad():
        _, w, q, a = scenes(4000, d)
        words = 100 * (lm(torch.cat([w, q[:, None]], 1))[:, -1].argmax(-1) == a).float().mean().item()
    lab.metric("The language model on boards in words", words, "%")

    lab.status("Training the projector", 0.5)
    if tune == "projector and language model":
        for p in lm.parameters():
            p.requires_grad = True
    proj = m.Projector(vd, td).to(d)
    lab.point("acc", "projector", 0, score(proj))
    before = score(proj)

    def see(s):
        x, _, q, a = scenes(256, d)
        ids = ids_of(q, a)
        t = m.answer_targets(ids, N + 1)
        return F.cross_entropy(forward(proj, x, ids).float().flatten(0, 1), t.flatten(), ignore_index=-100)
    fit([*proj.parameters(), *lm.parameters()], see, lab.steps(1000), d, lr=1e-3, on_step=lambda s, l: lab.point("acc", "projector", s, score(proj)))
    after, blind = score(proj), score(proj, True)
    n = sum(p.numel() for p in proj.parameters())
    share = 100 * n / (n + sum(p.numel() for x in (lm, eyes) for p in x.parameters()))
    lab.metric("Before training the projector", before, "%")
    lab.metric("After", after, "%", f"the projector is {share:.0f}% of all parameters")
    lab.metric("With the wrong picture", blind, "%", "each question gets somebody else's image")

    with torch.no_grad():
        x, w, q, a = scenes(500, d)
        out = forward(proj, x, ids_of(q, a))[:, -1].argmax(-1)
        v = F.normalize(proj(eyes(x)), dim=-1) @ F.normalize(lm.tok_emb.weight[:17], dim=-1).T
        near = v.argmax(-1)
        obj = w != 16
        lab.metric("Nearest word to an object patch", 100 * (near == w)[obj].float().mean().item(), "%", "how often it is the right one; nobody trained for this")
        lab.text("Six pictures", "\n".join(f"{scene_word(int(q[i])):14s} answered {scene_word(int(out[i])):7s} right is {scene_word(int(a[i])):7s} board: "
                                            + ", ".join(scene_word(int(z)) for z in w[i] if z < 16) for i in range(6)))
    lab.answer("proj", after)
    lab.answer("blind", blind)
    lab.goal(after >= 90, f"{after:.0f}% of the answers are right, target 90%.")
