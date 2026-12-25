META = dict(
    act=3, n=4, year=2025, title="Look things up", tag="DeepSeek Sparse Attention",
    minutes=20, concepts=["deepseek_sparse_attention"], models="DeepSeek V3.2, GLM-5, Mistral Large 4",
    brief="""
A window drops tokens by age. DSA drops them by **relevance**: a tiny scorer, the lightning indexer, rates every past token for every query, and the real attention only runs on the best `k`.

You write the indexer score, the causal top-k mask, and the loss that trains the indexer.

That loss is the interesting part. Top-k is a hard choice, so no gradient flows from the language-model loss into the indexer. DeepSeek warms it up separately: attention stays dense while the indexer learns to imitate the attention distribution through a KL term. Only then is the top-k switched on. We do the same.

One trap in the mask: token 2 asking for its best 8 tokens has only 3 candidates. `topk` fills the rest with **future** tokens scored `-inf`, and returns them without complaint.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/09_dsa/gpt_with_kv_dsa.py", symbol="class LightningIndexer", note="The scorer, with the ReLU and per-head weights from the V3.2 paper."),
          dict(repo="LLMs-from-scratch", path="ch04/09_dsa/gpt_with_kv_dsa.py", symbol="class MultiHeadAttentionWithDSA", note="How the selected indices become a mask. The KL warm-up is not part of this file; it is added here.")],
    reads=[dict(t="DeepSeek Sparse Attention From Scratch", u="https://sebastianraschka.com/blog/2026/deepseek-sparse-attention-from-scratch.html"),
           dict(t="Gallery: DeepSeek Sparse Attention", u="https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/"),
           dict(t="From DeepSeek V3 to V3.2", u="https://magazine.sebastianraschka.com/p/technical-deepseek")],
    hints=["Score: `relu(q_h . k / sqrt(index_dim))` for each index head, then a weighted sum with `W_w(x) / sqrt(index_heads)`. `einsum('bthd,bsd->bths')` does the first step.",
           "Mask the future with `-inf`, take `topk`, `scatter` True into a boolean tensor, and **and** it with the causal mask again.",
           "Target = attention weights averaged over heads, `.detach()`. Loss = `(target * (log target - log_softmax(index_scores))).sum(-1).mean()`, with forbidden positions set to a large negative number before the log-softmax."],
    predict=[dict(id="learned", q="The recall task has 232 tokens and 8 written values to look up. With a trained indexer and only **k = 4** tokens per query, what accuracy do you expect? (Dense attention gets about 100%, guessing 12.5%.)", lo=0, hi=100, step=1, start=50, tol=35, unit="%"),
             dict(id="lm", q="Now real text: a character model with 128 tokens of context, switched from dense to its best **k = 16** tokens without any further training. How much does validation loss rise?", lo=0, hi=1, step=0.01, start=0.5, tol=0.15, unit="nats")],
    knobs=[dict(id="kl", label="Weight of the KL loss", options=[0.1, 1.0], default=1.0)],
    goal="At k = 8, the trained indexer beats both the untrained one and the last 8 tokens by at least 40 points on the recall task.",
    debrief="""
With a trained indexer, a handful of the 232 tokens is enough for most of the recall. How much varies between runs: at k = 8 we have seen 73% and 98%. The newest-tokens rule stays at guessing, and an untrained indexer is not much better at small k. So the saving does not come from sparsity as such. It comes from **choosing well**, and choosing has to be trained.

On real text the switch to 16 of 128 tokens costs less than 0.01 nats, without any further training. Taking the 16 newest tokens costs about ten times more. Local context carries most of a character model, but not all of it.

DeepSeek then adds a second stage that you skipped: with top-k on, everything trains further, so the model can adapt to its own sparsity.

**What this code does not show is speed.** Your mask is applied to a dense attention matrix, exactly as in the reference, so nothing gets faster. A real kernel gathers the `k` keys and never computes the rest. Even then the indexer itself still scores all past tokens. It is just far cheaper per token than full attention. GLM-5.2 attacks that remaining cost by sharing one index across several layers.
"""
)
