META = dict(
    act=3, n=8, year=2025, title="Look two tokens ahead", tag="Multi-token prediction",
    minutes=20, concepts=["mtp"], models="DeepSeek V3/R1, GLM-4.5/4.7, Qwen3-Next, MiniMax M2, MiMo-V2-Flash",
    brief="""
Ordinary next-token training gives every position a single target: `h_t` predicts `x_{t+1}`. **Multi-Token Prediction (MTP)** adds lightweight chained heads that also predict `x_{t+2}` (and `x_{t+3}`) while sharing `tok_emb` and `out_head` with the main backbone.

That buys denser training gradients *and* a **built-in speculative drafter** at inference with zero separate draft model.

### Formula

```math
1. Chained MTP recursion (depth k = 1, ..., D):
   h^(0)      = backbone(x_{0..T-1})                                    # (b, T, d)
   h^(k)      = Block_k( W_proj [ LN_h(h^(k-1)_{:-1}) ; LN_e(Emb(x_{k..T-1})) ] )
   logits^(k) = out_head( final_norm( h^(k) ) )                         # (b, T−k, V)

2. Training loss (returns L_main directly if mtp_logits is empty or λ = 0):
   L_total = CE(logits^(0), targets) + (λ / D) · Σ_{k=1..D} CE(logits^(k), targets[:, k:])
```

### Target Alignment Table

```math
pos j | input x_j | targets[:, j] | main (k=0) | MTP 1 (k=1) | MTP 2 (k=2)
------+-----------+---------------+------------+-------------+------------
  0   |   x_0     |     x_1       |    x_1     |     x_2     |     x_3
  1   |   x_1     |     x_2       |    x_2     |     x_3     |     x_4
  j   |   x_j     |   x_{j+1}     |  x_{j+1}   |   x_{j+2}   |   x_{j+3}
```

### Speculative Decode Trace (`mtp_step`)

Given prefix `idx`, hidden state `h_last`, and already-chosen greedy token `t1`:
1. Draft `t2` with `h_draft = model.mtp[0](h_last, model.tok_emb(t1))` → `out_head(final_norm(h_draft))`.
2. Run **one** backbone pass on `cand = cat([idx, t1, t2], dim=1)[:, -model.ctx:]` → `h_new, logits_new`:

```math
cand position :   ...   -3 (idx[-1])   -2 (t1)          -1 (t2)
logits_new    :   ...     (t1)          verified_t2       t3
h_new slice   :   ...    h_last        h_new[:, -2:-1]   h_new[:, -1:]
```

- **Accepted** (`verified_t2 == t2`): emit `cat([t1, t2], dim=1)`, next state `h_new[:, -1:]`, next token `t3`, `True`.
- **Rejected** (`verified_t2 != t2`): emit `t1`, next state `h_new[:, -2:-1]`, next token `verified_t2`, `False`.
""",
    refs=[],
    reads=[
          dict(t='Better & Faster Large Language Models via Multi-token Prediction (Gloeckle et al., 2024)', u='https://arxiv.org/abs/2404.19737', paper=True),
          dict(t='DeepSeek-V3 Technical Report (DeepSeek-AI, 2024 — Section 2.2 chained MTP)', u='https://arxiv.org/abs/2412.19437', paper=True),
          dict(t='Gallery: Multi-Token Prediction', u='https://sebastianraschka.com/llm-architecture-gallery/mtp/'),
    ],
    hints=["In `MTPModule.forward(h_prev, next_emb)`: `torch.cat([self.norm_h(h_prev), self.norm_e(next_emb)], dim=-1)`, then `self.proj(...)`, then `self.block(...)`.",
           "In `mtp_loss`: `mtp_logits[k]` (0-indexed) has length `T - (k + 1)` and aligns with `targets[:, k + 1:]`. Average the extra cross-entropy terms and multiply by `lam`.",
           "In `mtp_step`: draft `t2` from `mtp_head(h_last, tok_emb(t1))`, verify `cat([idx, t1, t2])` in one backbone pass. Compare `logits[:, -2].argmax(-1)` against `t2`: if equal, keep `[t1, t2]` and take `logits[:, -1]` / `h[:, -1:]` for the next round; else keep `[t1]` and take `real_t2` / `h[:, -2:-1]`."],
    predict=[dict(id="accept", q="After training with MTP, the depth-1 head drafts token `t + 2` for free during greedy decoding. What share of its drafts does the main head **accept** on held-out Shakespeare?", lo=0, hi=100, step=1, start=45, tol=25, unit="%"),
             dict(id="gap", q="Same backbone, same 700 training steps. By how many nats does MTP change the **main head's** validation loss compared to plain next-token training? (Negative: MTP is better.)", lo=-0.15, hi=0.15, step=0.005, start=-0.02, tol=0.06, unit="nats")],
    knobs=[dict(id="lam", label="MTP loss weight (lambda)", options=[0.1, 0.3, 1.0], default=0.3),
           dict(id="depth", label="Extra lookahead heads", options=[1, 2], default=1)],
    goal="Lossless drafting matches plain greedy decoding 100% AND achieves at least 1.35 tokens per backbone pass.",
    debrief="""
**Free speculative decoding from inside the model.** The single-block MTP head adds a fraction of the backbone's parameters, shares both the embedding table and output projection, and still predicts the main head's exact greedy choice a large share of the time. Because every round verifies `t + 2` in parallel with predicting `t + 3`, every accepted draft gives you **two** tokens for one backbone pass—with zero change to the output text.

**Representation quality vs capacity.** At this tiny scale (4 layers, 192 width), asking the backbone to predict both `t + 1` and `t + 2` can either sharpen representations slightly or compete for capacity depending on `lambda`. Try raising `lambda` to `1.0`: pushing too hard on the harder `t + 2` objective pulls the backbone away from `t + 1`. DeepSeek V3 uses `lambda = 0.3` for most of pretraining and drops it to `0.1` at the end.

**Why chain causally?** Independent heads predicting `t + 2` directly from `h_t` have to guess `t + 2` without knowing *which* `t + 1` was chosen—bad whenever two continuations are both plausible. Feeding `emb(t + 1)` into the MTP module keeps the exact causal dependency while staying parallel during training.
""")
