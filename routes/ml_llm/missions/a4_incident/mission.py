META = dict(
    act=1, n=4, kind="incident", run_any=True, year=2020, title="The run that stalled", tag="Debug a training loop",
    minutes=15, concepts=["debugging"], models="",
    brief="""
**What we know.** The training loop was refactored to use gradient accumulation. The loss drops at first, then goes almost flat far too high. Nothing crashes, and the gradients are finite. Last month's run on the same data and model kept improving.

Run the experiment first and read the curves. Then answer the question below, fix the file, and make the tests pass.

There are three bugs. One does most of the damage. The other two would survive code review because this run hides them.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/appendix_d.py", symbol="def train_model(", note="A training loop with a schedule, one update per batch."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/ch05.py", symbol="def evaluate_model(", note="Compare what happens after the evaluation.")],
    reads=[
          dict(t='Decoupled Weight Decay Regularization (Loshchilov & Hutter, 2017 — AdamW)', u='https://arxiv.org/abs/1711.05101', paper=True),
          dict(t='Dropout: A Simple Way to Prevent Neural Networks from Overfitting (Srivastava et al., 2014)', u='https://jmlr.org/papers/v15/srivastava14a.html', paper=True),
          dict(t='Finetuning LLMs on a Single GPU Using Gradient Accumulation', u='https://sebastianraschka.com/blog/2023/llm-grad-accumulation.html'),
    ],
    hints=["Print the learning rate at every update. Compare it with `lr_at(update, updates, ...)`.",
           "What is the gradient of a sum of `accum` mean losses, compared with one large batch? Look at the gradient-norm chart. Why does AdamW not care, and why does clipping care?",
           "`evaluate` switches the model into another mode. Who switches it back?"],
    predict=[dict(id="cause", q="Which bug makes the loss go flat?", options=["The gradients are not cleared between updates", "The learning-rate schedule runs too fast", "The targets are shifted by one position too many", "Dropout is active during evaluation"])],
    knobs=[dict(id="accum", label="Micro-batches per update", options=[2, 4, 8], default=4)],
    debrief="""
**1. The schedule counts micro-batches.** With 4 micro-batches per update, the learning rate reaches its floor after a quarter of the run. This is the bug that costs the loss. Its signature: the curve goes flat at a point that moves when you change the accumulation setting. Try the knob.

**2. The loss is not divided by the number of micro-batches.** Gradients are `K×` too large. AdamW normalises by gradient size, so you hardly notice. Clipping does notice: with a threshold of 1.0 it now cuts almost every step. With SGD this bug would be loud.

### Why AdamW Hides Bug 2 (While Clipping Exposes It)

```math
True large-batch gradient:  ∇_θ L_full = (1 / K) Σ_{k=1..K} ∇_θ L_k
Unscaled accumulation:      g' = K · g

AdamW moments scale with K and K²:
  m' = K · m,    v' = K² · v
  m̂' / (√v̂' + ε) ≈ (K · m̂) / (K · √v̂) = m̂ / √v̂     ← K cancels out!

Gradient clipping sees the raw norm:
  ‖g'‖₂ = K · ‖g‖₂                                  ← K does NOT cancel!
```

**3. evaluate() leaves the model in eval mode.** Dropout is off from the first evaluation on. Training loss looks a little better, and the model overfits more on a longer run.

Two of the three are invisible in the loss. Test the parts: one accumulated step against one large batch, and the logged learning rate against the formula.
""")
