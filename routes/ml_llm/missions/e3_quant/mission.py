META = dict(
    act=5, n=3, year=2023, title="Round it", tag="Quantisation and QAT",
    minutes=15, concepts=["quant"], models="gpt-oss (MXFP4), Kimi K2 Thinking (INT4), Gemma 3 QAT",
    brief="""
Take a trained model and round its weights to a few bits. The number of bits gets the headlines. The **granularity of the scale** does the work.

Write symmetric absmax fake quantisation (per-tensor and per-group), the straight-through estimator (STE) that lets gradients pass through rounding, and the honest storage cost with scales included.

### Formula

```math
1. Symmetric absmax fake quantisation (b bits, levels {−q_max, …, +q_max}):
   q_max = 2^(b−1) − 1                        (1 for 2-bit, 3 for 3-bit, 7 for 4-bit)
   s     = max(max(|w|) / q_max, 10⁻⁸)        (clamp_min(1e-8) guards all-zero groups)
   q     = clamp(round(w / s), −q_max, q_max)
   ŵ     = q · s                              ⇒  worst-case error  |ŵ − w| ≤ s / 2

2. Straight-Through Estimator (QAT):
   ŵ_STE = w + stopgrad(Q(w) − w)             ⇒  forward: Q(w),   backward: ∂ŵ_STE / ∂w = 1

3. Effective storage per weight (group size g, scale width b_scale = 16 bits):
   b_eff = b  (per-tensor)    or    b_eff = b + b_scale / g  (per-group)
```

### Shapes & Contracts

- `quantize(w, bits, group_size=None)`: `w` has shape `(out, in)` → returns `(out, in)`.
  - When `group_size` is given (`in % group_size == 0`), group along the **input** dimension: reshape `(out, in) → (out, in // g, g)`, take `abs().amax(dim=-1, keepdim=True)`, quantise, and reshape back to `(out, in)`.
  - Guard **both** per-tensor and per-group scales with `.clamp_min(1e-8)` so an all-zero tensor or group never produces `0 / 0 = NaN`.
- `quantize_ste(w, bits, group_size=None)`: same shape `(out, in)`, forward equals `quantize(...)`, backward gradient is `1` everywhere.
- `bits_per_weight(bits, group_size=None, scale_bits=16)`: returns `bits` when `group_size is None`, else `bits + scale_bits / group_size`.

The experiment quantises the Shakespeare model, and then a copy with **planted outliers**: one value channel per head multiplied by 20 and undone in the next layer. The function is identical. The weights are not.

There is no quantisation code in Raschka's two repos. This mission is written for the game.
""",
    refs=[],
    reads=[
          dict(t='LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale (Dettmers et al., 2022 — emergent outliers)', u='https://arxiv.org/abs/2208.07339', paper=True),
          dict(t='GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (Frantar et al., 2022)', u='https://arxiv.org/abs/2210.17323', paper=True),
          dict(t='Estimating or Propagating Gradients Through Stochastic Neurons (Bengio et al., 2013 — Straight-Through Estimator)', u='https://arxiv.org/abs/1308.3432', paper=True),
          dict(t='The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits (Ma et al., 2024 — BitNet b1.58)', u='https://arxiv.org/abs/2402.17764', paper=True),
          dict(t='From GPT-2 to gpt-oss, which covers its MXFP4 weights', u='https://magazine.sebastianraschka.com/p/from-gpt-2-to-gpt-oss-analyzing-the'),
    ],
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
