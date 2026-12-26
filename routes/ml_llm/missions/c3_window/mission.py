META = dict(
    act=3, n=3, year=2025, title="Forget on purpose", tag="Sliding-window attention",
    minutes=18, concepts=["swa"], models="Gemma 3, OLMo 3, gpt-oss, MiMo-V2-Flash",
    brief="""
GQA and MLA make each cached token smaller. The cache still grows with the context. A sliding window stops the growth: a layer that only looks back `W` tokens never needs older entries again, so it can drop them.

Implement the band mask, the **rolling cache**, and the layer pattern (`r` window layers, then one global layer, as in Gemma 3).

Where people slip: after trimming, index 0 of the cache is no longer position 0 of the text. Build the mask from *distances*, counted back from the newest token. And think about how many old entries the next token can still see. It is not `W`.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/06_swa/gpt_with_kv_swa.py", symbol="class MultiHeadAttentionWithSWA", note="His version, with the same trimming step."),
          dict(repo="LLMs-from-scratch", path="ch04/10_kv-sharing/gpt_with_kv_sharing.py", symbol="class MultiHeadAttentionWithKVSharing", note="A further step used by Gemma 4: later layers reuse the keys and values of earlier ones.")],
    reads=[dict(t="Gallery: sliding-window attention", u="https://sebastianraschka.com/llm-architecture-gallery/swa/"),
           dict(t="Gallery: KV sharing", u="https://sebastianraschka.com/llm-architecture-gallery/kv-sharing/"),
           dict(t="Longformer", u="https://arxiv.org/abs/2004.05150")],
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
