META = dict(
    act=1, n=3, year=2020, title="The boring parts", tag="Learning-rate schedule, clipping, weight decay",
    minutes=12, concepts=["schedule"], models="Every model in the gallery",
    brief="""
Three small functions sit in every training script, and few people can write them without looking: warmup with cosine decay, clipping by **global** norm, and weight decay that skips biases and norms.

Each has one classic mistake. The cosine must measure progress from the end of warmup. Clipping must use one scale for all tensors, or it changes the direction of the update. A norm scale should not be pulled towards zero.

We then sweep the learning rate twice, once with a constant rate and once with your recipe.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/appendix_d.py", symbol="def train_model(", note="Appendix D: warmup, cosine and clipping inside one training loop.")],
    reads=[dict(t="SGDR: cosine learning rates (Loshchilov, Hutter)", u="https://arxiv.org/abs/1608.03983"),
           dict(t="On the difficulty of training recurrent networks (gradient clipping)", u="https://arxiv.org/abs/1211.5063")],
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
