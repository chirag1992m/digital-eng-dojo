import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.gpt import GPT

NAME = "my first entry"        # shown on the leaderboard
NOTE = "what is special here"
BATCH = 64
AUX_WEIGHT = 0.0               # weight of MoE balancing losses, if you use them


def build(vocab, parts):
    """Return your entry model for the 40-second TinyStories race (VOCAB = 96, CTX = 128).

    Hard limits:
      - Parameters: <= 2,000,000 total (active + inactive). Tying out_head.weight = tok_emb.weight saves vocab * dim.
      - KV cache:   <= 1,024 bytes/token at CTX = 128, counted in bf16 (2 B/value):
          GQA / MQA      : L * 2 * n_kv * d_h * 2 B     (e.g. 5L MQA 6:1, d_h=32 -> 640 B/tok)
          MLA (latent)   : L * d_c * 2 B                (e.g. 4L, d_c=64         -> 512 B/tok)
          Sliding window : (min(W - 1, 128) / 128) * (2 * n_kv * d_h * 2 B) per windowed layer
        NOTE: cache_bytes() discovers caches by inspecting plain torch.Tensor attributes in vars(module)
        (NOT nn.Parameter or register_buffer) before vs after a cached pass of length 128.
        Store caches as plain attributes (e.g. self.cache_k) and clear them in reset_cache().

    parts("b4_gqa") loads your module from that mission (or reference if not yet passed):
        b1_rope.compute_rope_params, apply_rope     b2_block.RMSNorm, FeedForward
        b4_gqa.GroupedQueryAttention                c1_mla.MultiHeadLatentAttention
        c2_moe.MoEFeedForward                       c3_window.SlidingWindowAttention
        c5_deltanet.GatedDeltaNet
    GPT(vocab, dim, n_layers, n_heads, ctx, attn=, ff=, norm=, pos=) takes factories called with layer index.
    Any custom nn.Module works too if it implements model(idx), model(idx, use_cache=True), reset_cache(), aux()."""
    # TODO 1: construct and return a legal model (<= 2M params, <= 1,024 B/tok cache, causal, exact cache)
    raise NotImplementedError


def optimizers(model, parts):
    """Return a list of PyTorch optimizers that together own every parameter of `model` exactly once
    (no parameter omitted and no parameter placed in two groups)."""
    # TODO 2: e.g. AdamW with weight decay on 2D+ tensors and 0 decay on 1D norms/biases; fused=(dev == "cuda")
    raise NotImplementedError


def lr_scale(t):
    """Wall-clock LR multiplier for elapsed time fraction t in [0, 1] (spent / 40 s).
    Contract: finite, >= 0 for all t in [0, 1], and lr_scale(1.0) < 0.5 * max_t lr_scale(t)
    (e.g., short linear warmup over t < 0.04 followed by cosine decay down to ~0.03)."""
    # TODO 3: return a smooth warmup + cosine decay factor
    raise NotImplementedError
