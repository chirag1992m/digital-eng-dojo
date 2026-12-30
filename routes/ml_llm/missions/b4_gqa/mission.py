META = dict(
    act=2, n=4, year=2023, title="Share the keys", tag="Grouped-query attention",
    minutes=15, concepts=["gqa"], models="Llama 3, Qwen3, Mistral Small 3.1, gpt-oss",
    brief="""
At inference the KV cache is what fills your memory, not the weights. GQA keeps all `H` query heads, but gives them only `G = num_kv_groups` sets of keys and values so neighbouring query heads share one KV group.

### Formula & Regimes

```math
H query heads,  G = num_kv_groups,  group_size g = H / G:
  head_i = Attn(Q_i, K_{⌊i / g⌋}, V_{⌊i / g⌋})

Regimes:
  G = H      →  MHA (Multi-Head Attention,    cache ratio 1)
  1 < G < H  →  GQA (Grouped-Query Attention, cache ratio G / H)
  G = 1      →  MQA (Multi-Query Attention,   cache ratio 1 / H)

KV-cache saving factor:  H / G ×
```

### Shapes & Mask Polarity

```math
W_key, W_value:  d_in → G · d_head  (bias=False)
cached K, V:     (b, G, T_total, d_head)   ← store BEFORE repeat_interleave!
expanded K, V:   (b, H, T_total, d_head)   via .repeat_interleave(H // G, dim=1)

Mask polarity warning:
  F.scaled_dot_product_attention(..., attn_mask=bool_mask) uses True = ATTEND (tril),
  the opposite of masked_fill(..., -inf) which uses True = BLOCK (triu).
```

Implement the grouped projections, the **cache append** (before expansion), and the expansion back to `num_heads`. The classic bug: `repeat` gives `[K0, K1, K0, K1]` while `repeat_interleave` gives `[K0, K0, K1, K1]`—same shape, wrong head-to-group wiring.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/04_gqa/gpt_with_kv_gqa.py", symbol="class GroupedQueryAttention", note="The full version, with the causal mask written out by hand."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/llama3.py", symbol="class GroupedQueryAttention(", note="The same idea with RoPE, as used by Llama 3.")],
    reads=[
          dict(t='GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., 2023)', u='https://arxiv.org/abs/2305.13245', paper=True),
          dict(t='Fast Transformer Decoding: One Write-Head is All You Need (Shazeer, 2019 — MQA)', u='https://arxiv.org/abs/1911.02150', paper=True),
          dict(t='Gallery: GQA', u='https://sebastianraschka.com/llm-architecture-gallery/gqa/'),
    ],
    hints=["`W_key` and `W_value` project to `num_kv_groups * head_dim`, not to `d_out`. View them with `num_kv_groups` heads.",
           "Cache the **grouped** tensors (before expansion), and concatenate on the token dimension, `dim=2`. Caching after the expansion saves nothing.",
           "Expand with `keys.repeat_interleave(num_heads // num_kv_groups, dim=1)`: `[K1, K1, K2, K2]`. Plain `repeat` gives `[K1, K2, K1, K2]`."],
    predict=[dict(id="ratio", q="Llama 3 8B: 32 heads, 8 KV groups. How many times smaller is its KV cache than with one set per head?", lo=1, hi=32, step=1, start=16, tol=2, log=True, unit="×"),
             dict(id="mqa", q="In our small model with 8 heads, how much **worse** is validation loss with 1 KV group than with 8? (Both around 1.5.)", lo=0, hi=0.3, step=0.005, start=0.15, tol=0.05, unit="nats")],
    knobs=[dict(id="seeds", label="Seeds per setting", options=[1, 2, 3], default=1)],
    goal="At least 4× less cache for less than 0.05 nats of extra loss.",
    debrief="""
The cache shrinks exactly with the number of groups, and the loss barely moves. That asymmetry is why GQA went from paper to default within a year.

Compare the last bar with the noise between seeds before you believe a difference of 0.01. In larger models the gap between 1 group and 8 is clearer, which is why most settled between: Llama 3 8B shares each set among 4 heads, Command A+ among 16.

Notice what GQA does **not** fix: the cache still grows with every token. That needs MLA, a sliding window or a linear layer.
""")
