META = dict(
    act=2, n=1, year=2021, title="Rotate, don't add", tag="Rotary position embeddings",
    minutes=15, concepts=["rope"], models="Llama 3, Qwen3, DeepSeek V3, almost everyone since",
    brief="""
GPT-2 adds a learned vector for each position. RoPE instead **rotates** queries and keys by an angle that grows with the position. The dot product then depends only on the distance between two tokens.

Build the table of angles and the rotation. Use the half-split layout from the reference: dimension `i` pairs with `i + head_dim // 2`. Other code interleaves the pairs. Both are fine, but weights from one layout are garbage in the other.

`offset` looks pointless today. It will matter as soon as there is a KV cache.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/llama3.py", symbol="def compute_rope_params(", note="With the frequency smoothing that Llama 3.1 adds for long contexts."),
          dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/kv_cache/llama3.py", symbol="def apply_rope(", note="The version with an offset for cached decoding.")],
    reads=[dict(t="Understanding Positional Embeddings in Modern LLMs", u="https://magazine.sebastianraschka.com/p/understanding-positional-embeddings"),
           dict(t="RoFormer (Su et al.)", u="https://arxiv.org/abs/2104.09864"),
           dict(t="Extending context by position interpolation (Chen et al.)", u="https://arxiv.org/abs/2306.15595")],
    hints=["`inv_freq = 1 / theta_base ** (torch.arange(0, head_dim, 2) / head_dim)`. That is `head_dim // 2` numbers.",
           "`angles = positions[:, None] * inv_freq[None, :]`, then `torch.cat([angles, angles], dim=1)`, so that both halves of a pair share an angle.",
           "Rotation: `x * cos + torch.cat((-x2, x1), -1) * sin`, with rows `offset : offset + seq_len` of the table."],
    predict=[dict(id="learned", q="Both models train on 128 tokens and reach about 1.55 nats. We then read longer text. What is the loss of the **learned-position** model at positions 128 to 256?", lo=1.4, hi=6, step=0.05, start=2, tol=1.2, unit="nats"),
             dict(id="rope", q="And the **RoPE** model at positions 128 to 256?", lo=1.4, hi=6, step=0.05, start=2, tol=0.6, unit="nats")],
    knobs=[dict(id="theta", label="theta_base", options=[100, 10000, 1000000], default=10000)],
    goal="RoPE is at least 0.5 nats better than learned positions, past the training length.",
    debrief="""
Learned positions fall off a cliff at token 129, because those rows of the table were never trained.

RoPE has no table to run out of, but it does not extrapolate for free either. Loss holds for a few dozen tokens and then climbs steadily. The model now meets **distances** it has never seen, and the softmax has more tokens to spread over.

The proof is the third RoPE curve. Let each token see only the last 128, and the same weights work at position 1,000 as well as at 100. Position is not the problem. Distance is.

Squeezing all positions by 8 fails badly here. It is known to work for large models after a short fine-tune, but this character model relies on exact neighbours, and you have just put 8 of them where one used to be. Zero-shot tricks need testing on your own model.
""")
