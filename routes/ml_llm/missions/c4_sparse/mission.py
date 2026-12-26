META = dict(
    act=3, n=4, year=2025, title="Look things up", tag="DeepSeek Sparse Attention",
    minutes=20, concepts=["deepseek_sparse_attention"], models="DeepSeek V3.2, GLM-5, Mistral Large 4",
    brief="""
A sliding window drops tokens by age. **DeepSeek Sparse Attention (DSA)** drops them by *content*: a tiny **lightning indexer** scores every past token for every query, and full attention runs only on the top `k` candidates.

Because `topk` is discrete, no gradient flows from the language-model loss into the indexer. DSA trains the indexer in two stages: first keep attention dense (`topk=None`) while training the indexer via KL divergence to imitate the head-averaged attention distribution; then turn `topk` on.

### Formula

```math
1. LightningIndexer(x):
   q = W_q(x) ∈ ℝ^(b, t, H_I, d_I)        k = W_k(x) ∈ ℝ^(b, s, d_I)  [shared]
   w = W_w(x) ∈ ℝ^(b, t, H_I)

   raw[b, t, h, s] = ReLU( (q[b, t, h] · k[b, s]) / √d_I )
   I[b, t, s]      = Σ_{h=1..H_I} (w[b, t, h] / √H_I) · raw[b, t, h, s]

2. Causal top-k mask (scores: (b, t, s), t == s):
   scores_masked = masked_fill(scores, ~causal, −∞)
   idx           = topk(scores_masked, min(k, t), dim=−1).indices
   allowed       = scatter(False, −1, idx, True) & causal

3. Indexer KL loss (target = head-averaged attention, detached):
   target  = weights.mean(dim=1).detach()                      # (b, t, s)
   log q   = log_softmax(masked_fill(index_scores, ~allowed, −1e9), dim=−1)
   log p   = log(clamp_min(target, 1e−9))
   L_index = mean_{b, t} Σ_s target[b, t, s] · (log p[b, t, s] − log q[b, t, s])
```

### Shapes & Traps

- **Both scaling factors in `LightningIndexer`:** scale the dot product by `1 / √index_dim` *before* `ReLU`, and scale the head weights `W_w(x)` by `1 / √index_heads` *before* summing over index heads.
- **Early-row trap in `topk_mask`:** row `t = 0` has only 1 valid causal candidate, yet `topk` always returns `min(k, T)` indices — padding with future `-inf` entries without warning. Intersecting `& causal` after `scatter` removes those future slots.
- **NaN-safe KL in `index_loss`:** `index_scores` and `allowed` have shape `(b, t, s)`, while `weights` has shape `(b, num_heads, t, s)`. Mask disallowed entries with `-1e9` (not `-inf`) and clamp `target` with `clamp_min(1e-9)` before `.log()`, otherwise `0 * (-inf)` or `0 * log(0)` produces `NaN`.
- **Two-way gradient cut:** `x.detach()` stops `L_index` from bending earlier layers, and `target.detach()` stops `L_index` from bending `W_Q, W_K, W_V`.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/09_dsa/gpt_with_kv_dsa.py", symbol="class LightningIndexer", note="The scorer, with the ReLU and per-head weights from the V3.2 paper."),
          dict(repo="LLMs-from-scratch", path="ch04/09_dsa/gpt_with_kv_dsa.py", symbol="class MultiHeadAttentionWithDSA", note="How the selected indices become a mask. The KL warm-up is not part of this file; it is added here.")],
    reads=[
          dict(t='DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DeepSeek-AI, 2025 — DeepSeek Sparse Attention)', u='https://arxiv.org/abs/2512.02556', paper=True),
          dict(t='Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (Yuan et al., 2025)', u='https://arxiv.org/abs/2502.11089', paper=True),
          dict(t='DeepSeek Sparse Attention From Scratch', u='https://sebastianraschka.com/blog/2026/deepseek-sparse-attention-from-scratch.html'),
          dict(t='Gallery: DeepSeek Sparse Attention', u='https://sebastianraschka.com/llm-architecture-gallery/deepseek-sparse-attention/'),
          dict(t='From DeepSeek V3 to V3.2', u='https://magazine.sebastianraschka.com/p/technical-deepseek'),
    ],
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
