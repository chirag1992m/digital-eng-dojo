META = dict(
    act=3, n=7, year=2025, title="Gates and no positions", tag="Gated Attention and NoPE",
    minutes=18, concepts=["gated_attention", "nope"], models="Qwen3-Next, Arcee Trinity, SmolLM3, Kimi Linear",
    brief="""
Softmax forces every query's attention weights to sum to 1. Even when a head has nothing useful to add, it must still emit a full weighted sum—fueling attention sinks and large activation spikes at high learning rates.

**Gated Attention** (Qwen3-Next) gives each head an exit: multiply the merged attention output by `sigmoid(W_gate(x))` before `out_proj`. Now a head can close its gate cleanly based on the current token.

**NoPE** (SmolLM3, Kimi Linear) attacks a different bottleneck: RoPE encodes sharp local distances, but breaks on unseen long-range gaps past the training length. Dropping RoPE removes phase wrap altogether, at a cost to local syntax—so modern models mix RoPE and NoPE layers (`3:1`).

Write `is_nope_layer` and `GatedAttention`. The experiment tests both halves: language modeling at normal and high learning rates, then key-value recall extrapolated to **8×** the training gap.
""",
    refs=[],
    reads=[dict(t="Gated Attention for Large Language Models (Qiu et al., 2025)", u="https://arxiv.org/abs/2505.06708"),
           dict(t="SmolLM3: 3:1 RoPE and NoPE layers", u="https://huggingface.co/blog/smollm3"),
           dict(t="The Impact of Positional Encoding on Length Generalization (NoPE)", u="https://arxiv.org/abs/2305.19466"),
           dict(t="Gallery: Gated Attention", u="https://sebastianraschka.com/llm-architecture-gallery/gated-attention/")],
    hints=["`is_nope_layer(layer_idx, rope_per_nope)`: `(layer_idx + 1) % (rope_per_nope + 1) == 0`, the exact same cadence as global layers in sliding-window stacks.",
           "In `forward`, compute `q, k, v` of shape `(b, heads, t, head_dim)`. Rotate `q` and `k` only when `self.use_rope` is `True`.",
           "After computing attention context `y` and merging heads to `(b, t, d_out)`, apply `y = y * torch.sigmoid(self.W_gate(x))` when `self.gated` is `True`, then return `self.out_proj(y)`."],
    predict=[dict(id="gate_gain", q="On Shakespeare at a **high** learning rate (`0.015`), ungated RoPE lands near 1.90 nats. By how many nats does adding the sigmoid output gate improve validation loss?", lo=-0.05, hi=0.30, step=0.005, start=0.02, tol=0.06, unit="nats"),
             dict(id="nope_far", q="We train on key-value recall with a filler gap of **24** tokens (all models reach ~100%), then test with a gap of **192** tokens (8 options, guessing = 12.5%). What accuracy does **All NoPE** reach at gap 192?", lo=10, hi=100, step=1, start=40, tol=25, unit="%")],
    knobs=[dict(id="rope_per_nope", label="RoPE layers per NoPE layer", options=[1, 3], default=3),
           dict(id="high_lr", label="High learning rate", options=[0.01, 0.015, 0.02], default=0.015)],
    goal="Output gate improves high-LR validation loss over ungated RoPE, and All NoPE beats All RoPE by at least 50 points at recall gap 192.",
    debrief="""
**Why the output gate works.** Softmax attention is constrained to emit a convex combination of values on every step. Multiplying the merged head outputs by `sigmoid(W_gate(x))` before `out_proj` introduces input-dependent sparsity and nonlinearity right after attention. On Shakespeare it improves validation loss at normal learning rates (~0.02–0.03 nats) and opens an even wider gap at high learning rates (~0.06–0.07 nats) while damping peak residual activation spikes.

**The RoPE vs NoPE trade-off is stark.**
- On **local language modeling** (Shakespeare), explicit relative positions matter: `All NoPE` lags `RoPE + gate` by ~0.18 nats, while `3:1 RoPE/NoPE + gate` keeps almost all of RoPE's local sharpness (and matches it at high LR).
- On **long-range recall extrapolation** (trained at gap 24, tested at gap 192 with zero retraining), `All RoPE` collapses from **100% to ~12.5% (pure guessing)** because relative distances near 192 rotate keys into unseen phase angles. `All NoPE` has no positional rotation to wrap, so it stays near **99%** at 8× the training gap!

**Notice the subtle catch with `3:1 RoPE/NoPE` on synthetic recall:** because three RoPE layers can easily solve the short training gap (`24`), gradient descent lets them do all the work and leaves the single NoPE layer unused for retrieval—so it still drops at gap 192! Real hybrid models like SmolLM3 and Kimi Linear pair periodic NoPE layers with multi-stage long-context training so the unrotated layers actually learn to carry long-range lookups.
""")
