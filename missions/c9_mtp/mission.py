META = dict(
    act=3, n=8, year=2025, title="Look two tokens ahead", tag="Multi-token prediction",
    minutes=20, concepts=["mtp"], models="DeepSeek V3/R1, GLM-4.5/4.7, Qwen3-Next, MiniMax M2, MiMo-V2-Flash",
    brief="""
Ordinary language models train on one next-token loss at a time: position `t` only has to predict token `t + 1`. **Multi-Token Prediction (MTP)** adds lightweight heads that also predict `t + 2` (and `t + 3`), sharing the embedding table and output head.

DeepSeek V3 chains the heads causally: each MTP module takes the previous hidden state `h` and the embedding of the *next* token, normalises both, projects their concatenation back to `dim`, and runs one small transformer block.

That buys two things at once: denser training gradients that encourage representations to plan ahead, and a **built-in speculative drafter** at inference with zero separate draft model.

Write `MTPModule`, `mtp_loss`, and one `mtp_step` of lossless greedy drafting.
""",
    refs=[],
    reads=[dict(t="DeepSeek-V3 Technical Report (Section 2.2: Multi-Token Prediction)", u="https://arxiv.org/abs/2412.19437"),
           dict(t="Better & Faster Large Language Models via Multi-token Prediction (Gloeckle et al.)", u="https://arxiv.org/abs/2404.19737"),
           dict(t="Gallery: Multi-Token Prediction", u="https://sebastianraschka.com/llm-architecture-gallery/mtp/")],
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
