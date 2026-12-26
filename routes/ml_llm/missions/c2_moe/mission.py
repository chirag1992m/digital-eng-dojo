META = dict(
    act=3, n=2, year=2024, title="Route the tokens", tag="Mixture of experts",
    minutes=20, concepts=["moe"], models="DeepSeek V3, Qwen3 235B-A22B, gpt-oss, Llama 4",
    brief="""
Replace one dense feed-forward layer with `N` smaller SwiGLU experts and route each token to its `top_k` favourites. Stored parameters grow with `N`, while active compute per token grows only with `top_k`.

### Formula

```math
Routing (top-k FIRST, then softmax over the k winners only):
  scores        = x_flat W_gate                  # (M, N),  M = b · t
  topk_scores, topk_idx = topk(scores, k, dim=-1)# (M, k)
  topk_probs    = softmax(topk_scores, dim=-1)   # (M, k), rows sum to 1
  y_m           = Σ_{s=1..k} topk_probs[m, s] · Expert_{topk_idx[m, s]}(x_m)

Switch load-balancing loss (uses FULL softmax over all N experts):
  f_i  = (slots assigned to expert i) / (M · k)  # load, Σ f_i = 1, f_i ≤ 1/k
  P_i  = (1 / M) Σ_m softmax(scores_m)_i         # importance (ALL N experts!)
  L_aux = N · Σ_{i=1..N} f_i · P_i               # = 1 when uniform, > 1 when skewed
```

Notice the two different softmaxes:
- **Routing (`topk_probs`)** takes `softmax` over the `top_k` winners *only*, so every token's weights sum to 1 (with `top_k=1`, the winning weight is `1.0`).
- **Importance (`P_i`)** takes `softmax` over *all* `N` experts (in `float32`, **not detached**), so gradients push down overloaded experts and lift unused ones.

Note also the `1/k` load cap: because each token picks `k` *distinct* experts, even an expert chosen by every token holds at most `1/k` of all token-slots (`50%` for top-2).

### Shapes

- `x_flat`, `out`: `(M, dim)` where `M = b * t`
- Inside the expert loop `for e in range(num_experts)`: `rows, slots = (topk_idx == e).nonzero(as_tuple=True)` gives two 1-D index tensors of shape `(n_e,)`. Gather `h = x_flat[rows]` of shape `(n_e, dim)`, run expert `e`, multiply by `topk_probs[rows, slots, None]`, and accumulate into `out` with `out.index_add_(0, rows, ...)` (never overwrite with `=`, since every row receives `top_k` contributions).
- `self.load`: `(num_experts,)` detached; `self.aux_loss`: scalar tensor with `requires_grad=True`.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/07_moe/gpt_with_kv_moe.py", symbol="class MoEFeedForward", note="Top-k routing with a dispatch loop over the experts in use. It has no balancing loss; that part is added here."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class MoEFeedForward", note="The same layer inside his Qwen3 implementation.")],
    reads=[
          dict(t='Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (Shazeer et al., 2017)', u='https://arxiv.org/abs/1701.06538', paper=True),
          dict(t='Switch Transformers: Scaling to Trillion Parameter Models (Fedus et al., 2021 — balancing loss)', u='https://arxiv.org/abs/2101.03961', paper=True),
          dict(t='DeepSeekMoE: Towards Ultimate Expert Specialization (Dai et al., 2024)', u='https://arxiv.org/abs/2401.06066', paper=True),
          dict(t='Gallery: MoE', u='https://sebastianraschka.com/llm-architecture-gallery/moe/'),
    ],
    hints=["`topk_scores, topk_idx = scores.topk(self.top_k, dim=-1)`, then `topk_scores.softmax(-1)`. The kept weights must sum to 1 for each token.",
           "`rows, slots = (topk_idx == e).nonzero(as_tuple=True)` gives the tokens that chose expert `e` and the slot they put it in. Write back with `out.index_add_(0, rows, ...)`, because every token is written `top_k` times.",
           "`load = F.one_hot(topk_idx, N).float().sum(1).mean(0) / top_k` and `importance = scores.softmax(-1).mean(0)`. Do not detach `importance`."],
    predict=[dict(id="busy", q="8 experts, 2 per token, **no** balancing loss. In the last layer, what share of all token slots does the busiest expert take at the end? (A fair share is 12.5%.)", lo=12, hi=100, step=1, start=20, tol=20, unit="%"),
             dict(id="gain", q="A balanced MoE against a dense SwiGLU with the same **active** parameters: how much lower is the MoE's validation loss? (Negative means the MoE is worse.)", lo=-0.15, hi=0.3, step=0.005, start=0.15, tol=0.08, unit="nats")],
    knobs=[dict(id="aux", label="Weight of the balancing loss", options=[0.005, 0.02, 0.1], default=0.02)],
    goal="With balancing, no expert in the last layer takes more than 25% or less than 4% of the token slots.",
    debrief="""
Look at the heat map without balancing. All experts start near 12.5%. Within a few hundred steps one takes around 40% and another almost nothing. That expert's weights still sit in memory and cost you a full share of parameters.

Now compare the two losses. They are nearly the same. **Balancing did not buy a better loss here.** What it buys is hardware: in a real system experts live on different GPUs, and the slowest one sets the pace. An expert with 40% of the tokens means everyone else waits.

The MoE beats the dense layer by about 0.02 nats at equal active parameters, using four times as many stored ones. We saw 0.01 to 0.03 across three seeds, so it is real but small. The gap in real models is larger because they have far more to memorise than one megabyte of Shakespeare.

DeepSeek V3 dropped the auxiliary loss, since it pulls against the language-model loss. It adds a small bias to each expert's score instead, raised when the expert is idle and lowered when it is busy, and used only for choosing, not for weighting.
"""
)
