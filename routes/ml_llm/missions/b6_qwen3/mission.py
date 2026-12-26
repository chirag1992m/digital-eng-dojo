META = dict(
    act=2, n=6, year=2025, title="Load a real one", tag="Qwen3 0.6B in your own code",
    minutes=30, concepts=["qk_norm", "gqa", "kv_cache"], models="Qwen3 0.6B to 32B, and most of the gallery with small changes",
    brief="""
Everything in this act is one real model: RMSNorm, SwiGLU, RoPE, GQA, a KV cache, plus QK-Norm. If your parts are right, published Hugging Face weights will run cleanly in them. If one detail is wrong, you get fluent garbage or plain garbage.

Two pieces are missing: `Attention.forward`, and `name_map(n_layers)` mapping Hugging Face checkpoint keys to yours.

### Shapes & Dataflow (Qwen3 0.6B)

```math
d_model = 1024,  H = 16,  G = 8,  d_head = 128   (H · d_head = 2048 ≠ d_model!)

x:            (b, T, 1024)
Q:            (b, T, 2048) → (b, 16, T, 128) → q_norm → RoPE(offset)
K:            (b, T, 1024) → (b,  8, T, 128) → k_norm → RoPE(offset) → cache
V:            (b, T, 1024) → (b,  8, T, 128) ─────────────────────────► cache
K, V expand:  (b, 16, T_total, 128)          via repeat_interleave(H // G, dim=1)
SDPA context: (b, 16, T, 128) → (b, T, 2048) → out_proj → (b, T, 1024)
SwiGLU:       (b, T, 1024) → (b, T, 3072) → (b, T, 1024)
out_head:     tied to tok_emb.weight  (151,936 × 1024; no lm_head.weight in file)
```

### Why QK-Norm Must Precede RoPE

```math
RMSNorm scales each coordinate by a diagonal matrix Γ = diag(γ_1, ..., γ_{d_h}):
  R_m (Γ x)  ≠  Γ (R_m x)    whenever γ_i ≠ γ_{i + d_h/2}
Apply q_norm/k_norm AFTER splitting into heads and BEFORE apply_rope.
```

### Hugging Face Layer Suffixes (11 per layer `model.layers.{i}.*`)

- Attention projections: `self_attn.q_proj.weight`, `self_attn.k_proj.weight`, `self_attn.v_proj.weight`, `self_attn.o_proj.weight`
- QK-Norms: `self_attn.q_norm.weight`, `self_attn.k_norm.weight`
- SwiGLU MLP: `mlp.gate_proj.weight` (SiLU branch), `mlp.up_proj.weight` (linear branch), `mlp.down_proj.weight`
- Block norms: `input_layernorm.weight`, `post_attention_layernorm.weight`

The experiment downloads Qwen3-0.6B-Base from Hugging Face (about 1.2 GB, once) and then does surgery on it.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class GroupedQueryAttention(", note="QK-Norm, then RoPE, then the expansion."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="def load_weights_into_qwen(", note="The name mapping, written out in full. Look here last."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class TransformerBlock(", note="Pre-norm block.")],
    reads=[
          dict(t='Qwen3 Technical Report (Qwen Team, 2025)', u='https://arxiv.org/abs/2505.09388', paper=True),
          dict(t='Understanding and Implementing Qwen3 From Scratch', u='https://magazine.sebastianraschka.com/p/qwen3-from-scratch'),
          dict(t='Gallery: QK-Norm', u='https://sebastianraschka.com/llm-architecture-gallery/qk-norm/'),
          dict(t='Gallery: Qwen3 0.6B', u='https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-0-6b/'),
    ],
    hints=["Order in `forward`: project, view into heads, transpose, `q_norm`/`k_norm`, `apply_rope(x, cos, sin, offset)`, cache, expand groups, attend, merge with `num_heads * head_dim`, `out_proj`.",
           "`offset` is the number of tokens already in the cache, **before** you append. Rotated keys go into the cache, so old keys never get rotated again.",
           "The Hugging Face names look like `model.layers.0.self_attn.q_proj.weight`, `...self_attn.q_norm.weight`, `...mlp.gate_proj.weight`, `...input_layernorm.weight`. In SwiGLU, `gate_proj` is the branch that goes through SiLU: `fc1` here."],
    predict=[dict(id="kv", q="KV cache of Qwen3 0.6B per token, in bf16? 28 layers, 16 heads, 8 KV groups, head_dim 128.", lo=8, hi=512, step=8, start=256, tol=2, log=True, unit="KiB"),
             dict(id="worst", q="We delete one of the 28 layers at a time and measure the loss. Which deletion hurts most?", options=["The first layer", "One in the middle (10 to 18)", "The last layer"]),
             dict(id="theta", q="Same weights, but RoPE base 10,000 instead of 1,000,000. By how many nats per token does the loss go up, on 512-token windows?", lo=0, hi=6, step=0.05, start=3, tol=0.8, unit="nats"),
             dict(id="qk", q="And if we take out QK-Norm everywhere, but keep all weights? Extra nats per token:", lo=0, hi=15, step=0.1, start=2, tol=6, unit="nats")],
    goal="Loss below 4 nats per token with the real weights. Random guessing is 11.9.",
    debrief="""
Your class now runs a model that somebody else trained. That is the strongest test there is: 310 tensors, and every one has to sit in the right place.

**Layer deletion.** Most layers can go one at a time for a few tenths of a nat, because the residual stream carries the signal past the hole and neighbours do overlapping work. The first two or three are different. They turn raw embeddings into the features every later layer expects, and without the first one the model is about as good as random guessing. This is why pruning methods remove layers from the middle and the back.

**RoPE base.** The shift from 1,000,000 to 10,000 looks brutal and costs little on short windows. The highest frequencies, which encode "the token right before me", are almost the same for both bases. The slow ones differ, and those matter for distance. Expect the damage to grow with context length. That softness is what makes context extension by changing frequencies (NTK scaling, YaRN) possible at all.

**QK-Norm.** Here the opposite happens. The weights learned to rely on normalised queries and keys, so the raw dot products have a scale the model has never seen, and softmax saturates. A part that is nearly invisible in training curves can be load-bearing in the finished model. An ablation done by *removal* answers a different question than one done by *retraining without it*.

**Cache.** 2 × 28 layers × 8 groups × 128 × 2 bytes. The gallery lists the same number.
""")
