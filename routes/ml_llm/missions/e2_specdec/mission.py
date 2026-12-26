META = dict(
    act=5, n=2, year=2022, title="Let the intern draft", tag="Speculative decoding",
    minutes=20, concepts=["specdec"], models="Any served model; MTP heads in DeepSeek V3, GLM-4.5 and Qwen3-Next serve as built-in drafters",
    brief="""
Decoding one token takes a full pass through the big model, and at batch size 1 that pass is mostly waiting on memory bandwidth. A small draft model guesses `k` tokens, the big target model scores all of them in **one** pass, and you keep the prefix that survives.

The remarkable part: with the right accept and resample rule, the output has *exactly* the distribution of the big model—never an approximation. A tempting shortcut, resampling from `p` after a rejection, is biased, and the tests measure how far off it is.

### Formula

```math
1. Accept / reject rule for draft token t_i ~ q_i  (u_i ~ Uniform(0, 1)):
   accept with prob min(1, p_i(t_i) / q_i(t_i))   ⇔   reject iff  u_i · q_i(t_i) ≥ p_i(t_i)

2. Residual distribution on first rejection at position i:
   r(x) = max(p(x) − q(x), 0) / Z,    Z = Σ_x max(p(x) − q(x), 0)
   Guard: if Z == 0 (i.e. p == q), return p to avoid 0 / 0.

3. Exactness proof (3 lines — why output x follows target p exactly):
   P(accept x) = q(x) · min(1, p(x) / q(x)) = min(p(x), q(x))
   P(reject)   = 1 − Σ_y min(p(y), q(y))    = Σ_y max(p(y) − q(y), 0) = Z
   P(output x) = min(p(x), q(x)) + Z · (max(p(x) − q(x), 0) / Z) = p(x)

4. Expected tokens emitted per target pass (acceptance rate α, draft length k):
   E[tokens / round] = (1 − α^(k+1)) / (1 − α)     (ranges from 1 at α=0 to k+1 at α=1)
```

### Shapes & Why `k + 1` Target Distributions

- `residual(p, q)`: `p`, `q` have shape `(vocab,)` → `(vocab,)`.
- `verify(draft_tokens, draft_probs, target_probs, generator=None)`:
  - `draft_tokens`: list of `k` ints sampled from `draft_probs`: `(k, vocab)`.
  - `target_probs`: **`(k + 1, vocab)`** — the target model processes `k + 1` input tokens in one forward pass (the last accepted prefix token plus the `k` draft tokens). Rows `0 .. k - 1` verify the `k` drafts; row `k` gives **one free bonus token** if all `k` drafts survive.
  - Pass `generator=generator` to both `torch.rand` and `torch.multinomial`.

The experiment trains a 16-layer target and a small draft, then times real generation with your `verify` in the loop.

There is no speculative decoding in Raschka's two repos. This mission follows Algorithm 1 of the Leviathan paper.
""",
    refs=[],
    reads=[
          dict(t='Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2022)', u='https://arxiv.org/abs/2211.17192', paper=True),
          dict(t='Accelerating Large Language Model Decoding with Speculative Sampling (Chen et al., 2023)', u='https://arxiv.org/abs/2302.01318', paper=True),
          dict(t='Gallery: multi-token prediction', u='https://sebastianraschka.com/llm-architecture-gallery/mtp/'),
    ],
    hints=["Accept token `t` if `u * q[t] < p[t]`. That equals `u < p/q` without dividing by a small number.",
           "After a rejection, the target has already had its chance to accept `t`. What is still missing from `p` is `max(p - q, 0)`: sample from that, renormalised, and stop the round.",
           "`target_probs` has k + 1 rows. If all k drafts survive, the last row gives one more token at no cost."],
    predict=[dict(id="accept", q="The draft has far fewer layers than the target, and both are trained on the same text. At temperature 0.8, how often does the **first** draft token survive?", lo=0, hi=100, step=1, start=40, tol=30, unit="%"),
             dict(id="speedup", q="What is the best measured speed-up over the target alone, over all k from 1 to 12?", lo=0.5, hi=6, step=0.05, start=4, tol=2.2, log=True, unit="×")],
    knobs=[dict(id="temperature", label="Temperature", options=[0.3, 0.8, 1.2], default=0.8),
           dict(id="draft_layers", label="Draft layers", options=[1, 2, 4], default=2)],
    goal="At least 1.2× faster than the target alone, measured.",
    debrief="""
Agreement between a small and a large model is high because most tokens are easy. It is not a sign that the draft is good: it only has to be good *where the target is sure*.

The gain is much smaller than the number of accepted tokens suggests. A round costs one target pass **plus** `k` draft passes **plus** the bookkeeping, and at k = 1 that eats most of the profit. With longer drafts, the share of surviving tokens drops, since one rejection discards everything behind it, so speed peaks at a middling k. Compare the two lines in the acceptance chart: long drafts do a little worse than the first token's rate predicts, because later guesses are built on earlier guesses.

**What this measures.** Our target is small, so its pass is limited by launching GPU kernels layer by layer, not by memory bandwidth as in a real 70B model. The mechanism is the same (one long pass is cheaper than many short ones), the constants are not. With a bigger gap between target and draft, the paper measures 2× to 3× on an 11B T5. Under heavy batching the gain shrinks, because the GPU is no longer idle.

MTP heads and block drafters attack the `k` draft passes, which are the part you can still remove.
""")
