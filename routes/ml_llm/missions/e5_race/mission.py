META = dict(
    act=5, n=5, year=2026, title="Forty seconds", tag="The race", kind="race",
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
           "The clock counts wall-clock seconds, not steps. Fuse QKV into one `nn.Linear`, fuse SwiGLU's gate and up projections into one `nn.Linear(dim, 2 * hidden)`, use `F.rms_norm`, and pass `fused=True` to `AdamW` on CUDA.",
           "Call `scaled_dot_product_attention(..., is_causal=True)` when there is no cache—an explicit mask tensor blocks the fastest kernel. Tying `out_head.weight = tok_emb.weight` and using MQA (`6:1` or `8:1`) frees budget for a 5th layer and a larger batch."],
    predict=[dict(id="winner", q="Your own entry aside: which rival that respects both limits ends with the lowest loss?", options=["mini Llama 3", "mini DeepSeek V3", "mini Gemma 3", "mini Qwen3-Next", "mini Kimi K2"]),
             dict(id="delta", q="The Qwen3-Next miniature loops over tokens in Python. How many steps does it finish, as a share of what GPT-2 finishes?", lo=1, hi=100, step=1, start=50, tol=2, log=True, unit="%")],
    knobs=[dict(id="field", label="Who runs", options=["everyone", "me and mini Llama 3", "only me"], default="everyone")],
    goal="A legal entry with a lower loss than every legal rival in the run.",
    debrief="""
**Wall-clock changes the winner.** In earlier missions we held the number of *steps* fixed, so fancier layers and optimisers only had to beat the baseline per step. Put everyone on the same 40-second clock and hardware utilisation takes over.

**Look at the rivals on the step-count chart:**
- **mini Llama 3** (GQA 8:2, SwiGLU, RMSNorm, AdamW) usually wins the legal field around `0.74` nats because it stays inside fast dense matmuls and finishes ~3,100–3,800 steps. **mini Gemma 3** finishes right behind it.
- **mini DeepSeek V3** (MLA + MoE) does more Python dispatching per step, finishing fewer than half as many steps in the same 40 seconds.
- **mini Kimi K2** (adding our Python Newton-Schulz Muon loop) finishes only ~500 steps: at 2M parameters and batch 64, Newton-Schulz's fixed per-step kernel launches cost more time than they save! At 100M+ parameters and large batches, that overhead becomes tiny and Muon pulls far ahead.
- **mini Qwen3-Next** finishes only **~2%** as many steps as GPT-2 (~78 vs ~3,880). Its teaching `GatedDeltaNet` loops over 128 tokens in Python per layer, proving why real linear-attention models depend on chunked parallel kernels (`parallel_scan` / FlashLinearAttention).

**How to beat the field:** spend the full 2M parameter budget cleanly (MQA `6:1` keeps KV cache at 640 B/token even with 5 layers, and tied embeddings free extra parameters), eliminate kernel launch overhead (fused QKV, fused SwiGLU `gate_up`, `F.rms_norm`, `is_causal=True`, fused `AdamW`), and raise batch size + learning rate so the GPU stays saturated. That pushes past 4,000 steps and drops validation loss near `0.71` nats.
""",
)
