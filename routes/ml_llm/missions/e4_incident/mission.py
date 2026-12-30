CAUSE = "Rejected draft tokens stay in the target KV cache"
META = dict(
    act=5, n=4, kind="incident", run_any=True, year=2024, title="The draft that poisoned the cache", tag="Debug speculative decoding",
    minutes=15, concepts=["specdec", "kv_cache"], models="Any served model using speculative decoding with a KV cache",
    brief="""
**From the inference team, 03:10.**

> Speculative decoding is live in staging. It runs faster than plain decoding and raises no errors. Yet two checks failed: the model's logits after speculative generation no longer match a fresh forward pass on the exact same generated text, and even on a toy 5-token distribution the sampled frequencies are skewed away from the target model.

### Shapes & Interfaces

- `residual(p, q)`: `p`, `q` `(vocab,)` → `(vocab,)`.
- `verify(draft_tokens, draft_probs, target_probs, generator=None)`: `draft_tokens` (`k` ints), `draft_probs` `(k, vocab)`, `target_probs` `(k + 1, vocab)` → accepted prefix + 1 token.
- `speculative_generate(target, draft, start, n, temp, k, gen, cpu, on_round=None)`: `start` `(1, P)` → generated token list `seq`. `rollback(model, pos)` rewinds a cached model's `current_pos` to `pos`.

Run the experiment first and inspect both charts. Then commit to a diagnosis, fix the file, and make all tests pass.

There are **two** separate silent bugs: one in the cache management inside `speculative_generate`, and one in the rejection step inside `verify`.
""",
    refs=[],
    reads=[
          dict(t='Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2022)', u='https://arxiv.org/abs/2211.17192', paper=True),
    ],
    hints=["After a rejection at draft token `i`, `target` already pushed all `k` draft tokens into its KV cache. What sits at the tail of `target`'s cache on the next round?",
           "Calling `rollback(target, len(seq) - 1)` rewinds `target` to the last token before the newly sampled replacement, so the next round overwrites the rejected slots.",
           "Inside `verify`, after rejecting a draft token, sampling directly from `target_probs[i]` double-counts tokens where `q > p`. Sample from the normalised residual `clamp_min(p - q, 0)` instead."],
    predict=[dict(id="cause", q="Why do the cached target logits diverge from a fresh full forward pass right after the first rejection?", options=[
        "Temperature is applied twice to the draft logits",
        CAUSE,
        "The draft model is not using causal attention",
        "The bonus token at position k is dropped when all drafts are accepted"])],
    knobs=[dict(id="k", label="Draft length k", options=[2, 4, 6], default=4)],
    debrief="""
### Root-Cause Analysis

```math
Bug 1 (KV-cache rollback invariant):
  At the end of every round, seq ends with the newly sampled token c = seq[-1],
  which has NOT yet been processed by target. Therefore target's cache must hold
  exactly positions 0 .. len(seq) - 2:
    target.current_pos == len(seq) - 1      ← enforced by rollback(target, len(seq) - 1)
  Next round feeds [c, d_0, …, d_{k-1}] (k + 1 tokens) cleanly overwriting rejected slots.

Bug 2 (biased rejection resampling):
  Broken (resample from p):   P_broken(x) = min(p(x), q(x)) + (1 − α) · p(x)
     where α = Σ_y min(p(y), q(y)). Whenever q(x) > p(x), P_broken(x) = (2 − α) p(x) > p(x)!
  Fixed  (resample residual): P_fixed(x)  = min(p(x), q(x)) + max(p(x) − q(x), 0) = p(x)
```

**Bug 1, stale KV cache after rejection.** During verification, the target model runs a forward pass over all `k` draft tokens at once, writing all `k` keys and values into its KV cache. Whenever draft token `i` is rejected, tokens `i .. k-1` are discarded from `seq`—but without `rollback(target, len(seq) - 1)`, their keys and values remain inside `target`'s cache. Every subsequent token appends *after* those phantom slots and attends to text that was never generated, so `target`'s cached logits diverge immediately after the first rejection.

Notice why nothing crashed: the preallocated cache buffer had room to spare, and `inp` kept appending valid shapes. A single equivalence test—comparing cached target logits after speculative generation against a fresh uncached forward pass on the same tokens—catches it in milliseconds.

**Bug 2, resampling from `p` instead of the residual.** When `verify` falls back to `target_probs[i]` on rejection, tokens that the draft over-predicted (`q > p`) already received their full `p` probability mass through acceptance (`min(p, q) = p`) and then get a *second* chance during rejection resampling (`+(1 − α)p`). Sampling from `clamp_min(p - q, 0)` normalised to 1 is the only rule that makes speculative decoding mathematically lossless.
""")
