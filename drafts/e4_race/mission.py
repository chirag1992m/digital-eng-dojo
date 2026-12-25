META = dict(
    act=5, n=4, year=2026, title="Forty seconds", tag="The race", kind="race",
    minutes=45, concepts=[], models="miniatures of GPT-2, Llama 3, DeepSeek V3, Gemma 3, Qwen3-Next and Kimi K2",
    brief="""
Everyone gets the same 40 seconds on your GPU and the same 22 MB of children's stories (TinyStories). Lowest validation loss wins.

Two limits make it a design problem: **2,000,000 parameters**, active or not, and **1024 bytes of KV cache per token**. Full attention with 4 layers of width 192 already needs 3072 bytes, so the cache has to be earned with GQA, MLA, windows or a linear layer.

The clock counts seconds, not steps. A layer that learns more per step but runs at half the speed has to prove it.

Write `build`, `optimizers` and `lr_scale`. The rivals are built from the parts that you wrote, where your tests passed.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/llama3.py", symbol="class GroupedQueryAttention(", note="GQA and RoPE in one layer, the combination most entries start from."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/qwen3.py", symbol="class GroupedQueryAttention(", note="The same with QK-Norm.")],
    reads=[dict(t="Raschka: The Big LLM Architecture Comparison", u="https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison"),
           dict(t="Gallery: compare two models", u="https://sebastianraschka.com/llm-architecture-gallery/compare/"),
           dict(t="modded-nanogpt, the speedrun that made Muon known", u="https://github.com/KellerJordan/modded-nanogpt")],
    hints=["Get something legal first: `GPT(vocab, 192, 4, 8, 128, attn=..., ff=..., norm=...)` with your GQA at 2 groups costs 768 bytes per token.",
           "`split_params` from the Muon mission gives you two lists: hidden matrices, and the rest. Return `[Muon(hidden, lr=1e-2), AdamW(rest, lr=3e-3)]`.",
           "For speed, call `scaled_dot_product_attention(..., is_causal=True)` when there is no cache. A mask tensor blocks the fastest kernel."],
    predict=[dict(id="winner", q="Your own entry aside: which rival that respects both limits ends with the lowest loss?", options=["mini Llama 3", "mini DeepSeek V3", "mini Gemma 3", "mini Qwen3-Next", "mini Kimi K2"]),
             dict(id="delta", q="The Qwen3-Next miniature loops over tokens in Python. How many steps does it finish, as a share of what GPT-2 finishes?", lo=1, hi=100, step=1, start=50, tol=2, log=True, unit="%")],
    knobs=[dict(id="field", label="Who runs", options=["everyone", "me and mini Llama 3", "only me"], default="everyone")],
    goal="A legal entry with a lower loss than every legal rival in the run.",
    debrief="DEBRIEF",
)
