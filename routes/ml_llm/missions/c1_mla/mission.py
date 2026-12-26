META = dict(
    act=3, n=1, year=2024, title="Cache the latent", tag="Multi-head latent attention",
    minutes=15, concepts=["mla"], models="DeepSeek V3 and R1, Kimi K2, Mistral Large 3",
    brief="""
GQA shrinks the KV cache by storing fewer heads. **Multi-Head Latent Attention (MLA)** stores *no heads at all*: it compresses each token into one shared low-rank **latent** vector `c_t`, caches only `c_t`, and up-projects full-size keys and values for every head on demand.

### Formula

```math
c_t = x_t W_DKV                         # compress to shared latent
K   = heads(c W_UK),   V = heads(c W_UV) # rebuild full K, V for all heads
Y   = Attn(Q, K, V) W_O

Cache per token (1 layer, fp16 = 2 B):
  MHA:  2 · H · d_h · 2 B = 2 · d_out · 2 B
  GQA:  2 · G · d_h · 2 B
  MLA:  d_c · 2 B                       (no factor 2: K and V share c)
  DeepSeek V3 (all L layers):  L · (d_c + d_rope) · 2 B
```

### Shapes

- `x`: `(b, t_new, d_in)`, `queries`: `(b, num_heads, t_new, head_dim)`
- `latent`: `(b, t_new, latent_dim)` → concatenated with `self.cache_c` along `dim=1` to `(b, total, latent_dim)`
- `keys`, `values`: `(b, num_heads, total, head_dim)` rebuilt from the **entire** cached latent

Two rules to get right: cache `latent` **before** up-projecting (or you save nothing), and up-project the full concatenated sequence, not just the new token.

**Why DeepSeek V3 adds a separate RoPE key:** At inference, `q_t (c_s W_UK)ᵀ = (q_t W_UKᵀ) c_sᵀ` lets `W_UK` be absorbed into `W_Q` without materialising full keys. A position-dependent RoPE rotation `R_s` breaks that absorption because `R_s` does not commute with `W_UK`. So V3 caches a tiny decoupled key of `rope_dim` numbers per token just for position. Write `v3_cache_bytes` at the bottom.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/05_mla/gpt_with_kv_mla.py", symbol="class MultiHeadLatentAttention", note="The version this mission is adapted from."),
          dict(repo="LLMs-from-scratch", path="ch04/05_mla/memory_estimator_mla.py", symbol="def ", note="His estimator for comparing the MHA, GQA and MLA caches.")],
    reads=[
          dict(t='DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (DeepSeek-AI, 2024 — MLA)', u='https://arxiv.org/abs/2405.04434', paper=True),
          dict(t='Gallery: MLA', u='https://sebastianraschka.com/llm-architecture-gallery/mla/'),
          dict(t='The Big LLM Architecture Comparison, section 1.1', u='https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison'),
    ],
    hints=["`latent = self.W_DKV(x)` has shape `(b, t, latent_dim)`. This is the only thing you cache, concatenated on `dim=1`.",
           "Keys are `W_UK(latent)` and values are `W_UV(latent)`, computed on the **concatenated** latent, then split into heads.",
           "Per layer and token, V3 stores `latent_dim + rope_dim` numbers. No factor 2 for keys and values: they share the latent."],
    predict=[dict(id="ratio", q="DeepSeek V3 has 128 heads of 128 dimensions, a 512-dim latent and a 64-dim RoPE key. How many times smaller is its cache than plain multi-head attention with the same heads?", lo=1, hi=200, step=1, start=20, tol=2.5, log=True, unit="×"),
             dict(id="gap", q="Our model has 8 heads of 32 dimensions. We shrink the latent from 64 to 8. How much does validation loss rise? (The 64 version lands near 1.66.)", lo=-0.05, hi=0.5, step=0.005, start=0.25, tol=0.08, unit="nats")],
    knobs=[dict(id="steps", label="Training steps", options=[400, 600, 1000], default=600)],
    goal="An MLA model with at most half the cache of one-group GQA, within 0.1 nats of 8-group attention.",
    debrief="""
Two results, and they pull in different directions.

**The arithmetic is spectacular.** V3's cache is 57 times smaller than full attention with the same heads. GQA would have to share one key-value set among more than 50 heads to match that.

**The small model is less impressed.** At equal bytes, one-group GQA beats MLA here (latent 64: both store 512 bytes per token, and MLA is about 0.03 nats behind). A 64-dim latent has to feed both keys and values for all 256 output channels, and at this width that bottleneck bites. The DeepSeek-V2 paper reports the opposite at its scale, where MLA matches or beats full attention. V3's latent of 512 is four times one head's width; ours is two. Treat "MLA is free" as a claim about large, well-tuned models.

What MLA gives you is a range that GQA cannot reach. Sharing stops at one group. The latent can keep shrinking, and you see the price rise smoothly.

One practical trap we hit while building this: two stacked matrices initialised at std 0.02 have a product that is far too small. With that init MLA was more than 0.2 nats worse. The experiment sets the std so that the *product* starts at 0.02.
"""
)
