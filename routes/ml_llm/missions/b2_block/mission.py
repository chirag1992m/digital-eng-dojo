META = dict(
    act=2, n=2, year=2023, title="The modern block", tag="RMSNorm, SwiGLU, QK-Norm",
    minutes=15, concepts=["rmsnorm", "silu", "qk_norm"], models="Llama 3 (without QK-Norm), Qwen3, OLMo 2, Gemma 3",
    brief="""
Three replacements turn a GPT-2 block into a modern Pre-Norm block: **RMSNorm**, **SwiGLU**, and **QK-Norm**.

### Formulas

```math
Pre-Norm block:
  x ──┬──► RMSNorm ──► Attn (+ QK-Norm) ──► (+) ──┬──► RMSNorm ──► SwiGLU ──► (+) ──► out
      └───────────────────────────────────────┘    └───────────────────────────┘

RMSNorm (compute in float32, cast back to x.dtype):
  RMSNorm(x) = (x / √(mean(x²) + ε)) · γ               γ ∈ ℝ^d (starts at 1)

SwiGLU (3 bias-free matrices: 3dh = 8d² ⇒ h = 8/3 · d for equal parameter count):
  SiLU(z)    = z · σ(z) = z / (1 + e⁻ᶻ)
  SwiGLU(x)  = (SiLU(x W_1) ⊙ (x W_2)) W_3

QK-Norm (per-head RMSNorm on Q and K, never V):
  q̂ = RMSNorm_q(q),   k̂ = RMSNorm_k(k)                 over head_dim
  |(q̂ · k̂) / √d_h| ≤ √d_h                              when γ = 1 (prevents logit explosion)
```

### Precision & Shapes

- `RMSNorm` must square in `float32` (`400²` overflows `float16`) and return `x.dtype` (multiplying `self.scale` before casting back to `x.dtype` here; note Qwen3's checkpoint multiplies `self.scale` after casting).
- `FeedForward`: `fc1, fc2: (emb_dim → hidden_dim)`, `fc3: (hidden_dim → emb_dim)`, all `bias=False`.
- `Attention`: `q_norm` and `k_norm` are **separate** `RMSNorm(head_dim)` modules applied after `split`, shape `(b, num_heads, t, head_dim)`.

They are often listed together as if they did the same job. We add them one at a time, at a normal learning rate and at one that is 10× too high.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class RMSNorm(", note="Computes in float32, like yours."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class FeedForward(", note="SwiGLU with three linear layers."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class GroupedQueryAttention(", note="Look for q_norm and k_norm.")],
    reads=[
          dict(t='Root Mean Square Layer Normalization (Zhang & Sennrich, 2019 — RMSNorm)', u='https://arxiv.org/abs/1910.07467', paper=True),
          dict(t='GLU Variants Improve Transformer (Shazeer, 2020 — SwiGLU)', u='https://arxiv.org/abs/2002.05202', paper=True),
          dict(t='Query-Key Normalization for Transformers (Henry et al., 2020 — QK-Norm)', u='https://arxiv.org/abs/2010.04245', paper=True),
          dict(t='Scaling Vision Transformers to 22 Billion Parameters (Dehghani et al., 2023 — QK-Norm at scale)', u='https://arxiv.org/abs/2302.05442', paper=True),
          dict(t='The Big LLM Architecture Comparison, section 2.2: QK-Norm', u='https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison'),
          dict(t='Gallery: QK-Norm', u='https://sebastianraschka.com/llm-architecture-gallery/qk-norm/'),
    ],
    hints=["`x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale`, computed on `x.float()`.",
           "SwiGLU: `fc3(F.silu(fc1(x)) * fc2(x))`.",
           "Create `RMSNorm(self.head_dim)` twice, and apply it after `split`. Then every head has unit-size queries, whatever the projection does."],
    predict=[dict(id="gain", q="At the high rate (0.03) the GPT-2 block gets stuck near 2.5 nats. How much better does the full modern block do?", lo=0, hi=1.2, step=0.02, start=0.2, tol=0.4, unit="nats"),
             dict(id="rms", q="At the **normal** rate, what does swapping LayerNorm for RMSNorm do to the loss? (Negative means better.)", lo=-0.2, hi=0.2, step=0.005, start=-0.1, tol=0.06, unit="nats")],
    knobs=[dict(id="high_lr", label="High learning rate", options=[0.01, 0.03], default=0.03), dict(id="seeds", label="Seeds per setting", options=[1, 2], default=1)],
    goal="At the high rate your block beats the GPT-2 block by 0.1 nats, and loses nothing at the normal rate.",
    debrief="""
At the normal rate the four blocks are within a few hundredths, which is close to seed noise in a model this small. RMSNorm in particular does nothing for quality. People use it because it is cheaper and just as good.

At the high rate three of the four are equally stuck. The logit chart shows why: queries and keys grow until `q · k` is in the thousands. Softmax becomes a hard argmax, its gradient vanishes, and attention stops learning. QK-Norm removes the runaway, because the logit can only grow through the learned scales.

So QK-Norm is **insurance**. You pay for it on a good day and see nothing. In a run with thousands of GPUs, where nobody can sweep the learning rate, that is worth having. It explains why OLMo 2, Qwen3 and Gemma 3 all adopted it.
""")
