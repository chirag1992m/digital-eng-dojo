META = dict(
    act=2, n=3, year=2020, title="Stop recomputing", tag="KV cache",
    minutes=15, concepts=["kv_cache"], models="Every model you have ever chatted with",
    brief="""
To write token 1,001, a plain GPT runs all 1,000 earlier tokens through every layer again. Because causal attention never lets a token see the future, past keys and values never change.

### Compute vs Memory

```math
Prompt length T_p, generating N new tokens:
  Without cache:  T_p + (T_p+1) + ... + (T_p+N-1)  =  O(N·T_p + N²)  tokens processed
  With KV cache:  T_p + 1 + 1 + ... + 1            =  T_p + N - 1    tokens processed

KV-cache memory:
  Bytes = 2 (K, V) · B · L · T_total · H · d_head · bytes_per_elem
```

### Shapes & Contracts

```math
queries:        (b, H, num_tokens, d_head)
keys, values:   (b, H, T_total, d_head)          concatenated along dim=2
mask slice:     self.mask[start : start + num_tokens, :T_total]
                (True = block future, False = attend; masked_fill(..., -torch.inf))
generate(idx):  1 prefill call on (b, T_p), then N - 1 decode calls on next_idx (b, 1)
```

Three things must agree: what you append along `dim=2`, **which rows of the mask** (`start : start + num_tokens`) the new queries read, and how many tokens `generate` feeds per step. If you only ever test 1-token decoding, a wrong mask goes unnoticed—the tests also feed multi-token chunks, as speculative decoding and multi-turn chat do.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/03_kv-cache/gpt_with_kv_cache.py", symbol="class MultiHeadAttention(", note="The changed lines are marked NEW."),
          dict(repo="LLMs-from-scratch", path="ch04/03_kv-cache/gpt_with_kv_cache.py", symbol="def generate_text_simple_cached(", note="The matching decoding loop."),
          dict(repo="LLMs-from-scratch", path="ch04/03_kv-cache/gpt_with_kv_cache_optimized.py", symbol="class MultiHeadAttention(", note="Allocates the cache once instead of concatenating.")],
    reads=[
          dict(t='Efficiently Scaling Transformer Inference (Pope et al., 2022 — KV-cache memory & latency)', u='https://arxiv.org/abs/2211.05102', paper=True),
          dict(t='Fast Transformer Decoding: One Write-Head is All You Need (Shazeer, 2019)', u='https://arxiv.org/abs/1911.02150', paper=True),
          dict(t='Understanding and Coding the KV Cache in LLMs from Scratch', u='https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms'),
          dict(t='Gallery: KV cache calculations', u='https://sebastianraschka.com/llm-architecture-gallery/kv-cache-calculations/'),
    ],
    hints=["`torch.cat([self.cache_k, keys], dim=2)`: with shape `(b, heads, tokens, head_dim)`, the token dimension is 2.",
           "`start` is the number of tokens cached **before** this call. The mask rows are `start : start + num_tokens`, the columns are all keys.",
           "`generate`: one call with the whole prompt, then loop: argmax, append, feed only `next_idx`."],
    predict=[dict(id="speedup", q="A model the size of GPT-2 small, batch of 8, with 1,024 tokens of context. The cache processes 1,025× fewer tokens per step. How much **faster** is the next token, measured on this machine?", lo=1, hi=1000, step=1, start=500, tol=5, log=True, unit="×")],
    knobs=[dict(id="batch", label="Batch size", options=[1, 8, 32], default=8)],
    goal="Identical greedy text, and at least 1.5× faster at 1,024 tokens.",
    debrief="""
The work per step dropped about a thousandfold, the time by far less. With the cache, a step handles one token per sequence, and most of the time goes into launching kernels and Python, not into arithmetic. The curve is almost flat until the context is long. This is why inference servers batch so aggressively: the GPU is close to idle.

Without the cache, time grows with the context, and at short lengths the difference is small. Try the batch knob: on an RTX 3090 we measured about 2× at batch 1 and about 40× at batch 32, for the same thousandfold saving in work.

The second chart is the bill. Memory grows linearly with tokens **and** with batch size, at 16 bits per number. This is the problem that grouped queries, latent attention, sliding windows and linear layers all attack. Most of the next act is about this one line.

`torch.cat` allocates a new tensor at every step. The optimized reference writes into a preallocated buffer.
""")
