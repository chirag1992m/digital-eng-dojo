"""Route 1: Modern ML & LLMs."""

ROUTE = dict(
    id="ml_llm",
    order=1,
    title="Modern ML & LLMs",
    tagline="Rebuild modern transformer and ML components from scratch, predict their behaviour, train them locally, and debug silent failures.",
    badge="PyTorch",
    runtime="torch",
    sidebar="gallery",
    hero=dict(
        game_title="Write the part. Predict the effect. Train it.",
        game_lead="Each mission removes one part of a modern model. You write it back in PyTorch, commit to a number, and a real run on your {device} settles it.",
        learn_title="Watch the computation, then read the code.",
        learn_lead="Each lesson plays one technique step by step with real numbers, next to the finished PyTorch code. No tests, no predictions, no points. You can run the full experiment on your {device} whenever you like.",
    ),
    acts=[
        dict(n=1, title="Baseline", desc="GPT-2, trained properly."),
        dict(n=2, title="The Llama block", desc="What changed between GPT-2 and Llama 3, and why serving forced it."),
        dict(n=3, title="Cheaper, longer, wider", desc="DeepSeek, Gemma and Qwen attack the cache, the FLOPs and the optimizer."),
        dict(n=4, title="Post-training", desc="A base model is raw material. Mask, prefer, reward, distill."),
        dict(n=5, title="Inference", desc="Same weights, more tokens per second."),
        dict(n=6, title="Beyond text", desc="Pictures, sensors, tables, 3D scans and weather. The transformer stays. What changes is how the data becomes tokens."),
    ],
    ranks=[
        [0.00, "Intern"],
        [0.12, "ML engineer"],
        [0.30, "Senior ML engineer"],
        [0.50, "Research engineer"],
        [0.72, "Staff research engineer"],
        [0.90, "Architecture lead"],
    ],
    concept_names=dict(
        rope="RoPE", rmsnorm="RMSNorm", moe="MoE", gqa="GQA", qk_norm="QK-Norm",
        swa="Sliding window", mtp="MTP", silu="SwiGLU", mla="MLA",
        gated_attention="Gated attention", gated_deltanet="Gated DeltaNet", nope="NoPE",
        deepseek_sparse_attention="Sparse attention", mhc="mHC", latent_moe="LatentMoE",
        kv_sharing="KV sharing", mha="MHA", shortconv="ShortConv", csa_hca="CSA/HCA", muon="Muon",
    ),
    lessons=["lessons-1.js", "lessons-2.js", "lessons-3.js", "lessons-4.js"],
)
