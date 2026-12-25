META = dict(
    act=3, n=2, year=2024, title="Route the tokens", tag="Mixture of experts",
    minutes=20, concepts=["moe"], models="DeepSeek V3, Qwen3 235B-A22B, gpt-oss, Llama 4",
    brief="""
Replace the feed-forward layer with several smaller ones and send each token to its `top_k` favourites. Parameters grow with the number of experts. Compute per token grows only with `top_k`.

Write three parts: the router (top-k first, **then** softmax over the winners), the dispatch loop, and a load-balancing loss.

The balancing loss is needed because routing feeds on itself. An expert that is slightly better early gets more tokens, trains more, and gets better still. Use the Switch Transformer form: `N * sum(load_i * importance_i)`, where `load` is the share of token slots each expert received and `importance` is its mean router probability.

Trap: `load` is a count, so it has no gradient. If `importance` has none either, the loss prints a number and changes nothing.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/07_moe/gpt_with_kv_moe.py", symbol="class MoEFeedForward", note="Top-k routing with a dispatch loop over the experts in use. It has no balancing loss; that part is added here."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class MoEFeedForward", note="The same layer inside his Qwen3 implementation.")],
    reads=[dict(t="Gallery: MoE", u="https://sebastianraschka.com/llm-architecture-gallery/moe/"),
           dict(t="Switch Transformers (the balancing loss)", u="https://arxiv.org/abs/2101.03961"),
           dict(t="DeepSeekMoE", u="https://arxiv.org/abs/2401.06066")],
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
