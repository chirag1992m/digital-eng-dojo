import torch
from lab.cached import CachedAttention
from lab.data import Chars
from lab.gpt import GPT
from lab.harness import ROOT, load_module
from lab.train import autocast, train

CAUSE = "Rejected draft tokens stay in the target KV cache"


def _models(lab, data):
    e2 = load_module(ROOT / "missions" / "e2_specdec" / "experiment.py", "e2_exp_for_inc")
    target = e2.model_for(lab, data, 384, 16, 900, "target", 0.0)
    draft = e2.model_for(lab, data, 256, 2, 700, "draft", 0.3)
    return target, draft


def run(m, lab, k=4):
    good = load_module(ROOT / "missions" / "e4_incident" / "solution.py", "e4_healthy")
    data, dev = Chars(lab.device), lab.device
    target, draft = _models(lab, data)
    start = data.val[None, 1000:1016]

    lab.chart("drift", "Target KV-cache error after each speculative round", "round", "max |cached logit − full pass logit|")
    lab.chart("dist", "Toy 5-token sampling check (20,000 draws, biased draft)", "token", "sampled probability", kind="bar")

    for idx, (name, mod) in enumerate((("this code", m), ("healthy", good))):
        lab.status(f"Running speculative generation: {name}", 0.5 + 0.2 * idx)
        rnd = [0]
        max_err = [0.0]

        def check_round(seq, acc, drafted):
            rnd[0] += 1
            x = torch.tensor([seq], device=dev)
            saved_pos = target.current_pos
            saved_ns = [b.att.n for b in target.blocks]
            with torch.inference_mode(), autocast(dev):
                cached = target(x[:, -1:], use_cache=True)[:, -1].float()
                full = target(x, use_cache=False)[:, -1].float()
            # restore cache right before that probe token
            target.current_pos = saved_pos
            for b, sn in zip(target.blocks, saved_ns):
                b.att.n = sn
            err = (cached - full).abs().max().item()
            max_err[0] = max(max_err[0], err)
            lab.point("drift", name, rnd[0], err)

        g, c = torch.Generator(dev).manual_seed(0), torch.Generator().manual_seed(0)
        with autocast(dev):
            seq = mod.speculative_generate(target, draft, start, 36, 0.8, k, g, c, on_round=check_round)
        lab.metric(f"Max cache logit error ({name})", max_err[0], "", f"cache len {target.current_pos} vs expected {len(seq) - 1}")
        lab.text(f"Generated text ({name})", data.decode(seq))

    # Distribution check
    lab.status("Checking exactness of the rejection sampler", 0.9)
    p = torch.tensor([0.45, 0.25, 0.15, 0.10, 0.05])
    q = torch.tensor([0.10, 0.15, 0.10, 0.45, 0.20])
    names = ["mat", "sofa", "floor", "roof", "bed"]
    for tok_name, pv in zip(names, p.tolist()):
        lab.bar("dist", tok_name, pv, "target p")
    for label, mod in (("this code", m), ("healthy", good)):
        counts = torch.zeros(5)
        g = torch.Generator().manual_seed(7)
        toks = torch.multinomial(q, 20_000, replacement=True, generator=g).tolist()
        p2, q1 = torch.stack([p, p]), q[None]
        for tok in toks:
            counts[mod.verify([tok], q1, p2, generator=g)[0]] += 1
        emp = counts / 20_000
        for tok_name, ev in zip(names, emp.tolist()):
            lab.bar("dist", tok_name, ev, label)
        lab.metric(f"Distribution max error ({label})", (emp - p).abs().max().item(), "", "over 20,000 draws")

    lab.answer("cause", CAUSE)
