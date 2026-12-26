META = dict(
    act=1, n=3, year=2020, title="The boring parts", tag="Learning-rate schedule, clipping, weight decay",
    minutes=12, concepts=["schedule"], models="Every model in the gallery",
    brief="""
Three small functions sit in every training script, and few people can write them without looking: linear warmup with cosine decay, **global** L2 gradient clipping, and decoupled weight decay that skips biases and norm scales.

### Formulas

```math
1. Warmup + cosine LR  (t = step, T_w = warmup_steps, T = total_steps):
   η(t) = η_0 + (η_peak - η_0) · (t / T_w)                     if t < T_w
   η(t) = η_min + (η_peak - η_min) · ½(1 + cos(π · p))         if t ≥ T_w
          where p = (t - T_w) / (T - T_w)

2. Global L2 gradient clipping:
   ‖g‖₂  = √( Σ_p Σ_i g_{p,i}² )
   scale = max_norm / (‖g‖₂ + 1e-6)
   if scale < 1:  g ← scale · g        (for every parameter gradient g)

3. Decoupled weight decay (AdamW):
   θ ← (1 - η λ) θ - η · update(g)
   λ = weight_decay   for p.dim() >= 2  (2-D+ weight matrices)
   λ = 0.0            for p.dim() <  2  (1-D biases and norm scales)
```

### Edge Cases & Traps

- Measure cosine `progress` from `warmup_steps`, not from step 0 (when `warmup_steps == 0`, skip warmup straight into cosine; if `step > total_steps`, clamp `progress` to `1.0`).
- Clipping must compute **one** global norm across all gradients and multiply every tensor by the **same** factor, returning the pre-clipping norm (leaving gradients untouched when `‖g‖₂ ≤ max_norm`).
- A norm scale sits near `1.0`; decaying it toward `0` shrinks layer outputs.

We then sweep the learning rate twice, once with a constant rate and once with your recipe.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/appendix_d.py", symbol="def train_model(", note="Appendix D: warmup, cosine and clipping inside one training loop.")],
    reads=[
          dict(t='SGDR: Stochastic Gradient Descent with Warm Restarts (Loshchilov & Hutter, 2016 — cosine LR)', u='https://arxiv.org/abs/1608.03983', paper=True),
          dict(t='On the Difficulty of Training Recurrent Neural Networks (Pascanu et al., 2012 — gradient clipping)', u='https://arxiv.org/abs/1211.5063', paper=True),
          dict(t='Decoupled Weight Decay Regularization (Loshchilov & Hutter, 2017 — AdamW)', u='https://arxiv.org/abs/1711.05101', paper=True),
    ],
    hints=["Warmup: `initial_lr + step * (peak_lr - initial_lr) / warmup_steps`. Afterwards: `progress = (step - warmup_steps) / (total_steps - warmup_steps)`.",
           "Global norm: the square root of the sum of all squared entries of **all** gradients. Multiply every gradient by `max_norm / total`, but only if that is below 1.",
           "`p.dim() >= 2` separates weight matrices from biases and norm scales."],
    predict=[dict(id="low", q="At a **low** peak rate of 3e-4 and a fixed number of steps, which ends with the lower loss?", options=["constant", "your recipe"]),
             dict(id="high", q="At a peak rate of 1e-2, how much better is your recipe than the constant rate?", lo=0, hi=2, step=0.05, start=0.2, tol=0.6, unit="nats")],
    knobs=[dict(id="warmup", label="Warmup, share of the run", options=[0.02, 0.1, 0.3], default=0.1)],
    goal="Your best run beats the best constant rate.",
    debrief="""
At low rates the constant run wins. Decay only takes away learning here, because the average rate is roughly halved and nothing was unstable. The recipe pays off higher up: it lets you use a peak rate that would wreck a constant run, and then it lands softly.

So the honest claim is not "a schedule is better". It is "a schedule moves the usable range upwards, and the best point in that range is lower". Compare each method at **its own** best rate, or you can prove anything.

Look at the gradient norm at 3e-2. Clipping limits the size of a step, not its quality, and at that rate your recipe suffers as well. What breaks there is attention itself, which is the subject of the block mission.
""")
