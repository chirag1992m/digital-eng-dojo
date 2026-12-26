META = dict(
    act=2, n=5, kind="incident", run_any=True, year=2023, title="Fine in eval, drunk in chat", tag="Debug cached decoding",
    minutes=15, concepts=["rope", "kv_cache"], models="",
    brief="""
**What we know.** Validation loss is healthy. The model was shipped. In the chat server, which decodes with the KV cache, the text falls apart soon after the prompt. The next user gets something even stranger.

Run the experiment. It reads the same held-out text twice, once in a full pass and once through the cache, and plots the loss by position.

There are three bugs in `CachedRopeAttention`. All of them live on the cached path, so no training metric can see them.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/kv_cache/llama3.py", symbol="class GroupedQueryAttention(", note="RoPE and cache together, done right. See start_pos."),
          dict(repo="LLMs-from-scratch", path="ch04/03_kv-cache/gpt_with_kv_cache.py", symbol="class MultiHeadAttention(", note="How the mask rows follow the pointer.")],
    reads=[
          dict(t='RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)', u='https://arxiv.org/abs/2104.09864', paper=True),
          dict(t='Efficiently Scaling Transformer Inference (Pope et al., 2022)', u='https://arxiv.org/abs/2211.05102', paper=True),
          dict(t='Understanding and Coding the KV Cache in LLMs from Scratch', u='https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms'),
          dict(t='Understanding Positional Embeddings in Modern LLMs', u='https://magazine.sebastianraschka.com/p/understanding-positional-embeddings'),
    ],
    hints=["Where does the loss first differ: inside the prompt, or at the first token decoded on its own? What is different for that token?",
           "Feed a chunk of 6 tokens onto a cache of 4. Write down the mask you expect, 6 rows by 10 columns, and compare it with the one the code builds.",
           "List everything `forward` changes on `self`. Then check that `reset_cache` undoes all of it."],
    predict=[dict(id="cause", q="What makes the first decoded token wrong?", options=["The causal mask hides the cached tokens", "New tokens get the wrong rotary position", "The cache concatenates along the wrong dimension", "The cached values were rotated, but the keys were not"])],
    knobs=[dict(id="prompt", label="Prompt length", options=[8, 32, 64], default=32)],
    debrief="""
**1. Every decoded token thinks it is token 0.** `apply_rope` was called without the offset. Keys in the cache carry their true positions, the new query does not, so all distances are wrong from the first decoded token on. This is the kink at the end of the prompt.

**2. Chunks see their own future.** The mask was only built when the cache was empty. One token at a time needs no mask, so the bug sleeps until someone feeds several tokens onto a cache: the second turn of a chat, or a speculative draft.

**3. `reset_cache` forgot the position counter.** The second conversation starts where the first one ended (`start != 0`), so its prompt goes in without a mask. That is the third curve, wrong from the first token. Note that shifting RoPE positions uniformly would be shift-invariant on its own; what breaks the second chat is `start != 0` bypassing the mask!

### Cached-RoPE Invariants

```math
1. Cache post-RoPE keys:
   k_cache[m] = R_m k_m   (rotated once at its true position m, never rotated again)
   New tokens at [start .. start + t - 1] MUST call apply_rope(..., offset=start)
   so (R_m q_m)ᵀ (R_n k_n) = q_mᵀ R_{n - m} k_n holds across prefill & decode.

2. Universal chunked causal mask (True = block, masked_fill(-inf)):
   q_pos = arange(start, start + t)       shape (t,)
   k_pos = arange(T_total)                shape (T_total,)
   mask  = q_pos[:, None] < k_pos[None, :]
   Handles prefill (start=0), 1-token decode, and multi-token chunks with one line.

3. Complete state reset:
   reset_cache() must reset cache_k, cache_v, AND self.pos = 0.
```

One test catches all three: random weights, random input, full pass against chunks of any size, twice in a row. It takes a second and needs no trained model.
""")
