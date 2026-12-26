META = dict(
    act=3, n=3, year=2025, title="Forget on purpose", tag="Sliding-window attention",
    minutes=18, concepts=["swa"], models="Gemma 3, OLMo 3, gpt-oss, MiMo-V2-Flash",
    brief="""
GQA and MLA shrink each cached token, yet the KV cache still grows linearly with context length. **Sliding-window attention** caps cache growth: a layer that only attends `W` tokens back never needs older keys again, so it evicts them.

### Formula

```math
Local key/query indices (relative to the possibly trimmed key tensor of length total):
  q_pos = [total − num_tokens, ..., total − 1]    # (num_tokens, 1)
  k_pos = [0, 1, ..., total − 1]                  # (1, total)
  dist  = q_pos − k_pos                           # (num_tokens, total)

Mask (SDPA polarity: True = attend, False = block):
  global (window = None):   mask = (dist ≥ 0)
  window (window = W):      mask = (dist ≥ 0) & (dist < W)

Rolling cache retention (stored after concatenating new keys):
  keep = total          if window is None
  keep = W − 1          if window = W     (so next token sees (W − 1) + 1 = W)

Stacked receptive field (L window layers):  1 + L · (W − 1) tokens
Gemma-style cadence (0-based layer_idx):    is_global ⟺ (layer_idx + 1) % (r + 1) == 0
```

### Shapes & Edge Cases

- `q`: `(b, num_heads, num_tokens, head_dim)`; `k, v` after cache concat: `(b, num_heads, total, head_dim)`.
- **Trim what you store, not `k, v` used in this step:** compute `start = max(0, total - keep)` and store `k[:, :, start:], v[:, :, start:]` in `self.cache_k, self.cache_v`. Note that `window = 1` sets `keep = 0`, storing an empty slice (`start = total`) — each token sees only itself.
- **Re-indexing after eviction:** once old tokens are dropped, index `0` of `k` is no longer position `0` of the text. Building `q_pos` and `k_pos` from `total = k.shape[2]` keeps `dist = q_pos - k_pos` exact for any prompt length or decode chunk size.
- `is_global(layer_idx, local_per_global)` is **0-based**: with `local_per_global = 5`, layers `5, 11, ...` are global; with `local_per_global = 0`, every layer is global.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/06_swa/gpt_with_kv_swa.py", symbol="class MultiHeadAttentionWithSWA", note="His version, with the same trimming step."),
          dict(repo="LLMs-from-scratch", path="ch04/10_kv-sharing/gpt_with_kv_sharing.py", symbol="class MultiHeadAttentionWithKVSharing", note="A further step used by Gemma 4: later layers reuse the keys and values of earlier ones.")],
    reads=[
          dict(t='Longformer: The Long-Document Transformer (Beltagy et al., 2020 — sliding-window attention)', u='https://arxiv.org/abs/2004.05150', paper=True),
          dict(t='Mistral 7B (Jiang et al., 2023 — rolling KV cache)', u='https://arxiv.org/abs/2310.06825', paper=True),
          dict(t='Gemma 3 Technical Report (Gemma Team, 2025 — 5:1 local/global interleaving)', u='https://arxiv.org/abs/2503.19786', paper=True),
          dict(t='Gallery: sliding-window attention', u='https://sebastianraschka.com/llm-architecture-gallery/swa/'),
          dict(t='Gallery: KV sharing', u='https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/'),
    ],
    hints=["`dist = q_pos - k_pos`. Allowed when `0 <= dist < window`. That window includes the token itself.",
           "The newest key has position `total - 1`, and the queries are the last `num_tokens` positions. Both follow from the length of the key tensor after concatenation, so trimming takes care of itself.",
           "Keep the last `window - 1` entries after the step. The next token adds itself and then sees exactly `window`. Trim what you **store**, not the keys you still need for this step."],
    predict=[dict(id="save", q="Gemma 3 27B has 62 layers in a 5:1 pattern with a 1,024-token window (52 local, 10 global). At 32K tokens of context, how many times smaller is its cache than with 62 global layers?", lo=1, hi=32, step=0.5, start=3, tol=2, log=True, unit="×"),
             dict(id="far", q="Three window layers with W=8, no global layer. The task: recall a value written 32 or more tokens ago (8 possible values). Accuracy after training?", lo=0, hi=100, step=1, start=50, tol=25, unit="%")],
    knobs=[dict(id="window", label="Window", options=[4, 8, 16], default=8)],
    goal="The 2:1 mix recalls values from 32 or more tokens ago at least 80% of the time, with less than half of the all-global cache.",
    debrief="""
The window-only model scores exactly what guessing scores beyond its reach. Three layers with a window of 8 can pass information back at most 3 × 7 = 21 tokens. One global layer among them repairs the recall completely, with about a third of the cache.

That is the whole argument for the Gemma-style mix: **most layers do local work, and a few carry everything that is far away.** At 32K tokens the 5:1 layout is 5.3 times smaller, not 6, because the window layers still keep their 1,024 tokens. Look at the second chart: the advantage only appears once the context is much longer than the window. At 1,024 tokens both lines meet.

An honest footnote: training this mix was harder than training the all-global model. With three window layers in front of one global layer, our small model got stuck in several trial runs. Our guess is that the first layers blur the tokens the global layer needs to match.

Gemma 4's small models go one step further and let the later layers reuse keys and values of earlier ones. See the second reference.
"""
)
