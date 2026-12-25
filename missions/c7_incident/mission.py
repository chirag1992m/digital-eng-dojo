META = dict(
    act=3, n=7, year=2025, title="The idle experts", tag="Debug an MoE layer", kind="incident", run_any=True,
    minutes=12, concepts=["moe"], models="",
    brief="""
**From the training channel, 02:14**

> The new MoE run is worse than the dense baseline we meant to replace. The load dashboard shows two experts doing most of the work. We *do* have a balancing loss, it is in the total loss with weight 0.02, and it prints sensible numbers. We raised the weight to 1.0. Nothing changed. The curves look the same.
>
> The unit tests check shapes. They pass.

Run the experiment first and look at the three charts. Then read the code. There are **two** separate bugs in `forward`, both one-liners that survive code review. One explains the load, the other one the loss.

The run named "healthy" uses a correct implementation with the same seed.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/07_moe/gpt_with_kv_moe.py", symbol="class MoEFeedForward", note="Compare how the expert outputs are written back.")],
    reads=[dict(t="Gallery: MoE", u="https://sebastianraschka.com/llm-architecture-gallery/moe/")],
    hints=["Raising the weight 50 times changed *nothing*. What does that say about the gradient of this term?",
           "Each token is handled by `top_k` experts, one after the other in the loop. What is left in `out[row]` when the loop ends?"],
    predict=[dict(id="cause", q="Why does the balancing loss not balance?", options=[
        "Its weight is still too small",
        "It is computed without a gradient, so the router never receives it",
        "Top-k is applied before the softmax",
        "The load is counted over token slots instead of tokens"])],
    knobs=[dict(id="aux", label="Weight of the balancing loss", options=[0.02, 1.0], default=0.02)],
    debrief="""
**Bug 1, the load.** Both statistics were computed under `torch.no_grad()`. For the count that is harmless, since a count has no gradient anyway. For the mean router probability it cuts the only path back to `self.gate`. The loss had a value and no effect. PyTorch does not complain, because the sum with the language-model loss still has a gradient.

A cheap guard: assert `aux_loss.requires_grad` once at start-up, or multiply a loss weight by 50 and check that *something* moves. The person on call did the second one and had the answer in hand.

Once it works, the weight matters a lot. In our run the healthy layer balanced just as well at 0.02 as at 1.0, but at 1.0 its validation loss was about 0.5 nats worse, because the router was busy being fair instead of being useful.

**Bug 2, the loss.** `out[rows] = ...` overwrites. A token that goes to experts 2 and 6 keeps only the output of expert 6, scaled by a weight below 1. You pay for two experts and get part of one. `index_add_` adds them up. The shape is right and the numbers are plausible, so only a test against a slow, obvious version finds it.
""")
