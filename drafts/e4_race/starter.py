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
    """Return the model. parts("b4_gqa") gives you your own module from that mission. Useful ones:
        b1_rope.compute_rope_params, apply_rope     b2_block.RMSNorm, FeedForward
        b4_gqa.GroupedQueryAttention                c1_mla.MultiHeadLatentAttention
        c2_moe.MoEFeedForward                       c3_window.SlidingWindowAttention
        c5_deltanet.GatedDeltaNet
    GPT(vocab, dim, n_layers, n_heads, ctx, attn=, ff=, norm=, pos=) takes factories called with the layer index.
    Any other nn.Module works too, if it offers model(idx), model(idx, use_cache=True), reset_cache() and aux()."""
    raise NotImplementedError


def optimizers(model, parts):
    """Return a list of optimizers. Together they must own every parameter exactly once."""
    raise NotImplementedError


def lr_scale(t):
    """Learning-rate factor for t, the share of the 40 seconds that is used up (0 to 1)."""
    raise NotImplementedError
