import torch
import torch.nn.functional as F
from lab.base_lm import base_lm
from lab.data import Chars
from lab.gpt import GPT
from lab.train import autocast, sample, train, val_loss


def run(m, lab, temperature=1.0, kchars=30):
    data, dev = Chars(lab.device), lab.device
    teacher = base_lm(lab, data).eval()
    full = data.train
    steps = lab.steps(600)
    lab.chart("val", "Student loss on held-out Shakespeare", "step", "nats per character", ref={"y": val_loss(teacher, data), "label": "teacher"})
    lab.chart("plaus", "Student's own text, judged by the teacher", "", "teacher's nats per character (lower: more plausible)", kind="bar")
    lab.chart("ent", "Spread of the student's distribution on its own text", "", "entropy, nats per character", kind="bar")

    def teach(x):
        with torch.no_grad(), autocast(dev):
            return teacher(x).float()

    def soft(model, x, y):
        t = teach(x)
        return m.forward_kl(model(x).float(), t, temperature)

    def hard(model, x, y):
        return m.hard_label_loss(model(x).float(), y)

    @torch.no_grad()
    def write(model, n, seed):
        g = torch.Generator(dev).manual_seed(seed)
        start = data.train[torch.randint(len(data.train) - 8, (n,), device=dev, generator=g)[:, None] + torch.arange(8, device=dev)]
        with autocast(dev):
            return sample(model, start, 88, temperature=1.0, gen=g)

    @torch.no_grad()
    def judge(model):
        ids = write(model, 256, 5)
        with autocast(dev):
            t, s = teacher(ids).float().log_softmax(-1), model(ids).float().log_softmax(-1)
        nll = -t[:, 7:-1].gather(-1, ids[:, 8:, None]).mean().item()
        return nll, -(s.exp() * s).sum(-1)[:, 7:].mean().item(), ids

    def student():
        lab.seed(0)
        return GPT(data.vocab, 128, 2, 4, 128).to(dev)

    res = {}
    data.train = full[:kchars * 1000]
    for i, (name, f) in enumerate((("hard labels", hard), ("forward KL", soft))):
        lab.status(f"Training the student with {name}", i / 3)
        s, seen = student(), []
        train(s, data, steps, lr=2e-3, eval_every=max(1, steps // 12), on_eval=lambda a, b, c: (lab.point("val", name, a, b), seen.append(b)), loss_fn=f)
        res[name] = (s, min(seen))  # early stopping for both, which flatters the one that overfits

    lab.status("On-policy: the student writes, the teacher grades", 2 / 3)
    s = student()
    s.load_state_dict(res["forward KL"][0].state_dict())
    lab.point("val", "then on-policy reverse KL", steps, res["forward KL"][1])
    opt = torch.optim.AdamW(s.parameters(), lr=3e-4, weight_decay=0.0)
    extra = lab.steps(200)
    for k in range(extra):
        ids = write(s, 64, 1000 + k)
        t = teach(ids)[:, 7:-1]
        s.train()
        with autocast(dev):
            out = s(ids).float()[:, 7:-1]
        loss = m.reverse_kl(out, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s.parameters(), 1.0)
        opt.step()
        if (k + 1) % max(1, extra // 5) == 0:
            lab.point("val", "then on-policy reverse KL", steps + k + 1, val_loss(s, data))
    res["then on-policy reverse KL"] = (s, val_loss(s, data))
    lab.status("Control: the same extra steps, but more forward KL on the same text", 0.9)
    c = student()
    c.load_state_dict(res["forward KL"][0].state_dict())
    res["control: more forward KL"] = (c, train(c, data, extra, lr=3e-4, warmup=0, min_lr=1.0, wd=0, eval_every=max(1, extra // 5), loss_fn=soft,
                                                on_eval=lambda a, b, _: lab.point("val", "control: more forward KL", steps + a, b)))
    data.train = full

    j = {}
    for name, (model, v) in {**res, "teacher itself": (teacher, 0)}.items():
        nll, ent, ids = judge(model)
        j[name] = nll
        lab.bar("plaus", name, nll)
        lab.bar("ent", name, ent)
        lab.text(f"Sample: {name}", data.decode(ids[0]))
    h, k, o, q = (res[n][1] for n in ("hard labels", "forward KL", "then on-policy reverse KL", "control: more forward KL"))
    lab.metric("Parameters, teacher / student", f"{teacher.n_params() / 1e6:.2f}M / {s.n_params() / 1e6:.2f}M")
    lab.metric("Held-out loss, hard labels", h, "nats", "best point of the run, before it overfits")
    lab.metric("Held-out loss, forward KL", k, "nats")
    lab.metric("Held-out loss, after on-policy", o, "nats")
    lab.metric("Held-out loss, control", q, "nats")
    lab.answer("soft", h - k)
    lab.answer("policy", j["forward KL"] - j["then on-policy reverse KL"])
    lab.goal(h - k > 0.05, f"With the same text, soft targets beat hard labels by {h - k:.3f} nats, target 0.05.")
