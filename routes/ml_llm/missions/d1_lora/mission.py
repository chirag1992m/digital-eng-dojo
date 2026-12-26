META = dict(
    act=4, n=1, year=2021, title="A small correction", tag="SFT masking and LoRA",
    minutes=20, concepts=["lora"], models="BTL-3 27B (rank 32), Phi-4-mini's vision and speech adapters",
    brief="""
Teach the Shakespeare base model one instruction: `say: once more` → `SHOUT: ONCE MORE`. You write both halves of the job: answer-only SFT masking and low-rank adapters (LoRA).

### Formula

```math
SFT target mask (position j of targets = ids[:, j + 1]):
  inputs  = ids[:, :-1],    targets = ids[:, 1:].clone()
  scored iff  prompt_len <= j + 1 < total_len   else  ignore_index (-100)

LoRA forward & inference merge:
  h = x Wᵀ + (α / r) · (x A) B          (W frozen; merge at inference: W + (α / r)(A B)ᵀ)
  A ~ Kaiming uniform (a = √5),  B = 0  ⇒  Δh = 0 at step 0

Why B = 0 and A ≠ 0 (and why A = B = 0 is dead):
  ∂L/∂B = (α / r) (x A)ᵀ (∂L/∂h)        ≠ 0 at step 0 because A ≠ 0
  ∂L/∂A = (α / r) xᵀ (∂L/∂h) Bᵀ         = 0 at step 0, nonzero once B moves

Trainable parameters per layer:
  LoRA = r · (d_in + d_out)    vs    Full = d_in · d_out
```

### Shapes

- `ids`: `(b, t)` → `inputs`, `targets`: `(b, t - 1)`; `prompt_lens`, `total_lens`: `(b,)` (broadcast against `pos = arange(1, t)`).
- `x`: `(..., in_dim)`, `A`: `(in_dim, rank)`, `B`: `(rank, out_dim)` → `LoRALayer(x)`: `(..., out_dim)`.
- **Boundary watch:** the first answer token sits at `ids[:, prompt_len]` and is predicted from the *last prompt token* at `inputs[:, prompt_len - 1]`, so it **must** be kept.
- **Freeze order:** freeze all base parameters *before* replacing every nested `nn.Linear` with `LinearWithLoRA`, otherwise you freeze your own adapters.

The experiment tunes full weights and ranks 1, 4 and 16 for the same number of steps, then asks what is left of the Shakespeare model.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/appendix_e.py", symbol="class LoRALayer", note="Appendix E."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/appendix_e.py", symbol="def replace_linear_with_lora(", note="There, freezing is done by the caller before this function."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/ch07.py", symbol="def custom_collate_fn(", note="Chapter 7 masks the padding with -100. Masking the instruction too is left as an exercise.")],
    reads=[
          dict(t='LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)', u='https://arxiv.org/abs/2106.09685', paper=True),
          dict(t='Practical Tips for Finetuning LLMs Using LoRA', u='https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms'),
          dict(t='Improving LoRA: DoRA from Scratch', u='https://magazine.sebastianraschka.com/p/lora-and-dora-from-scratch'),
    ],
    hints=["`targets[:, j]` is `ids[:, j + 1]`. It is an answer token if `prompt_len <= j + 1 < total_len`.",
           "`A` random, `B` zero. If both were zero, the gradient of each would be multiplied by the other: nothing ever moves.",
           "Freeze first and replace second, or you freeze your own adapters. Recurse into children that are not `nn.Linear`."],
    predict=[dict(id="r1", q="Full fine-tuning gets about 98% of the answer characters right. What does **rank 1** reach in the same 400 steps? (It trains 0.5% of the parameters.)", lo=0, hi=100, step=1, start=70, tol=35, unit="%"),
             dict(id="forget", q="With the rank-16 adapter **switched on**, by how much does the model's loss on plain Shakespeare rise? (Before: 1.51. Full fine-tuning: +2.8.)", lo=0, hi=8, step=0.1, start=0.5, tol=3, unit="nats")],
    knobs=[dict(id="alpha", label="Alpha", options=["2 × rank", "16"], default="2 × rank"),
           dict(id="steps", label="Steps", options=[200, 400, 800], default=400)],
    goal="Rank 16 gets more than 90% of the characters right.",
    debrief="""
Rank 16 matches full fine-tuning with 8% of the parameters. Rank 1 does not get there: copying a word while changing its case needs several coordinated changes, not one direction per layer.

**LoRA does not protect the old model.** With the adapter on, Shakespeare suffers about as much as after full fine-tuning, sometimes more. A low-rank update is small in parameters, not in effect. What LoRA gives you is a way back: take the adapter off, and the loss is exactly what it was. That is why serving stacks keep adapters separate and swap them.

**Masking the prompt** helped the task by about 10 points at equal steps, because no gradient went into predicting random prompts. Look at the scatter plot for the other side: the unmasked run forgot less. Its prompt loss kept a little Shakespeare in the training mix.

**Rank and alpha are coupled.** The factor is alpha / rank, so with alpha fixed at 16, rank 1 is scaled 16 times harder than rank 16. Set the knob to 16 and rank 1 does not learn at all. If somebody shows you a rank sweep at fixed alpha, they changed two things.
""")
