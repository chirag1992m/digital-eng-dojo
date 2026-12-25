META = dict(
    act=2, n=4, year=2023, title="Share the keys", tag="Grouped-query attention",
    minutes=15, concepts=["gqa"], models="Llama 3, Qwen3, Mistral Small 3.1, gpt-oss",
    brief="""
At inference the KV cache is what fills your memory, not the weights. Every head stores its own keys and values for every past token.

GQA keeps all query heads, but gives them only `num_kv_groups` sets of keys and values. Heads in the same group read the same set.

Implement the grouped projections, the **cache append**, and the expansion back to `num_heads`. The one classic bug: `repeat` and `repeat_interleave` give the same shape and different models.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/04_gqa/gpt_with_kv_gqa.py", symbol="class GroupedQueryAttention", note="The full version, with the causal mask written out by hand."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/llama3.py", symbol="class GroupedQueryAttention(", note="The same idea with RoPE, as used by Llama 3.")],
    reads=[dict(t="Gallery: GQA", u="https://sebastianraschka.com/llm-architecture-gallery/gqa/"),
           dict(t="GQA paper (Ainslie et al.)", u="https://arxiv.org/abs/2305.13245")],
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
