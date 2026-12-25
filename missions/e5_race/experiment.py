import math, pathlib
import torch
from lab.harness import emit, load_module
from lab.race import MAX_CACHE, MAX_PARAMS, SECONDS, cache_bytes, drive
from lab.stories import Stories
from lab.train import sample

R = load_module(pathlib.Path(__file__).with_name("rivals.py"), "rivals")
MINE = "my entry"


def cosine(t):
    return max(0.02, t / 0.05) if t < 0.05 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (t - 0.05) / 0.95))


def run(m, lab, field="everyone"):
    data = Stories(lab.device, lab)
    cache = {}

    def parts(mission):
        if mission not in cache:
            cache[mission] = lab.load(mission)
        return cache[mission][0]

    rivals = {"everyone": R.RIVALS, "me and mini Llama 3": [r for r in R.RIVALS if r[0] == "mini Llama 3"], "only me": []}[field]
    secs = SECONDS if lab.device == "cuda" else 15
    lab.chart("val", f"Validation loss, {secs} seconds of training", "seconds on the clock", "nats per character")
    lab.chart("cost", "Loss against cache", "cache, bytes per token", "final loss", kind="scatter")
    lab.chart("steps", "Steps that fit into the time", "", "steps", kind="bar")
    res = {}
    n = len(rivals) + 1

    def race(i, name, model, opts, sched, batch, aux, config, mine):
        lab.status(f"{name}: training for {secs} seconds ({i + 1} of {n})", i / n)
        model = model.to(lab.device)
        size, kv = sum(p.numel() for p in model.parameters()), cache_bytes(model, data.vocab)
        loss, steps = drive(model, data, opts(model), sched, batch, seconds=secs, aux_weight=aux, on_eval=lambda s, v: lab.point("val", name, s, v))
        ok = size <= MAX_PARAMS and kv <= MAX_CACHE and loss == loss
        res[name] = dict(loss=loss, steps=steps, kv=kv, ok=ok)
        lab.point("cost", name, kv, loss)
        lab.bar("steps", name, steps)
        lab.metric(name, loss, "nats", f"{steps} steps, {kv:.0f} B/tok" + ("" if ok else " (over limit)"))
        emit("race", row=dict(name=name, config=config, loss=loss, params=size, cache=kv, steps=steps, mine=mine, valid=ok))
        return model

    for i, (name, build, opt, aux, config, used) in enumerate(rivals):
        for u in used:
            parts(u)
        lab.seed(0)
        model = build(data.vocab, parts)
        opts = (lambda net: R.muon(parts, net)) if opt == "muon" else opt
        race(i, name, model, opts, cosine, 64, aux, config, f"{sum(cache[u][1] for u in used)} of {len(used)} parts")
        del model

    lab.seed(0)
    model = race(n - 1, MINE, m.build(data.vocab, parts), lambda net: m.optimizers(net, parts), m.lr_scale, m.BATCH, m.AUX_WEIGHT,
                 f"{m.NAME}: {m.NOTE}", "yes")
    start = torch.tensor([data.encode("Once upon a time")], device=lab.device)
    gen = torch.Generator(lab.device).manual_seed(0)
    lab.text("Your model writes", data.decode(sample(model, start, 300, 0.7, gen=gen)[0]))

    legal = {k: v for k, v in res.items() if v["ok"] and k != MINE}
    if field == "everyone" and legal:
        lab.answer("winner", min(legal, key=lambda k: legal[k]["loss"]))
        lab.answer("delta", 100 * res["mini Qwen3-Next"]["steps"] / res["mini GPT-2"]["steps"])
    if legal:
        best = min(legal, key=lambda k: legal[k]["loss"])
        gap = res[MINE]["loss"] - legal[best]["loss"]
        lab.metric("You against " + best, gap, "nats", "Negative means that you are ahead.")
        lab.goal(res[MINE]["ok"] and gap < 0, f"{res[MINE]['loss']:.3f} against {legal[best]['loss']:.3f} for {best}.")
