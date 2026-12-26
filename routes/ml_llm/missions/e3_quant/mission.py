META = dict(
    act=5, n=3, year=2023, title="Round it", tag="Quantisation and QAT",
    minutes=15, concepts=["quant"], models="gpt-oss (MXFP4), Kimi K2 Thinking (INT4), Gemma 3 QAT",
    brief="""
Take a trained model and round its weights to a few bits. The number of bits gets the headlines. The **granularity of the scale** does the work.

Write symmetric fake quantisation with one scale per tensor and with one scale per group of neighbouring weights, then the one-liner that lets gradients through the rounding, and the honest storage cost with scales included.

The experiment quantises the Shakespeare model, and then a copy with **planted outliers**: one value channel per head multiplied by 20 and undone in the next layer. The function is identical. The weights are not.

There is no quantisation code in Raschka's two repos. This mission is written for the game.
""",
    refs=[],
    reads=[dict(t="From GPT-2 to gpt-oss, which covers its MXFP4 weights", u="https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the"),
           dict(t="GPTQ (Frantar et al.)", u="https://arxiv.org/abs/2210.17323"),
           dict(t="BitNet b1.58", u="https://arxiv.org/abs/2402.17764")],
    hints=["`scale = w.abs().max() / qmax`, then `round(w / scale) * scale`. The largest weight lands exactly on the grid.",
           "Reshape to `(out, -1, group_size)`, take `abs().amax(-1, keepdim=True)`, quantise, reshape back. Clamp the scale so that an all-zero group does not divide by zero.",
           "`w + (quantize(w) - w).detach()`: the value is quantised, the gradient is that of `w`."],
    predict=[dict(id="group4", q="4 bits, one scale per 32 weights, no retraining. By how much does validation loss rise? (Full precision: 1.51.)", lo=0, hi=1.0, step=0.005, start=0.3, tol=0.12, unit="nats"),
             dict(id="outlier", q="4 bits, **one scale per tensor**, on the copy with 20× outliers. What is the validation loss?", lo=1.5, hi=4.5, step=0.05, start=1.6, tol=1.8, unit="nats")],
    knobs=[dict(id="outlier", label="Planted outlier size", options=[1, 5, 20, 100], default=20),
           dict(id="qat_steps", label="Quantisation-aware steps", options=[100, 200, 500], default=200)],
    goal="4 bits in groups of 32 cost less than 0.05 nats.",
    debrief="""
Without outliers, 4 bits are nearly free at any granularity. That is the easy case, and small freshly trained models are mostly the easy case.

**The planted outliers change everything for the per-tensor scale.** The largest weight sets the step size for all the others, so most of them round to zero, and the model is as good as untrained. Per-group scales contain the damage: only the outlier's 31 neighbours suffer. The price is one 16-bit scale per 32 weights, half a bit per weight. Real LLMs do have such outlier channels, which is why GGUF, GPTQ and MXFP4 all work in small groups.

At 2 bits (only −1, 0, +1 remain) rounding afterwards breaks this model even with groups. Training **through** the rounding for 200 steps brings back almost all of the loss. The weights move to places where the grid does not hurt.

Two limits. We only quantise weights here; quantised activations and KV cache have their own outlier problem. And loss is a mild judge: on long reasoning chains, small errors add up earlier than this number suggests.
""")
