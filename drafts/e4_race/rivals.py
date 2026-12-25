"""Miniatures of published recipes, built from the parts you wrote in earlier missions.
They copy the layout, not the scale. parts(id) returns your module for that mission, or the reference one."""
import torch
from lab.gpt import GPT, FeedForward

DIM, HEADS, LAYERS = 192, 8, 4


def init_mla(model):
    """The product of the two factors should start at std 0.02, as in the MLA mission."""
    for b in model.blocks:
        std = (0.02 / b.att.W_DKV.weight.shape[0] ** 0.5) ** 0.5
        for w in (b.att.W_DKV, b.att.W_UK, b.att.W_UV):
            torch.nn.init.normal_(w.weight, std=std)
    return model


def adamw(model, lr=3e-3):
    return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))]


def muon(parts, model):
    c6 = parts("c6_muon")
    hidden, rest = c6.split_params(model)
    return [c6.Muon(hidden, lr=1e-2), torch.optim.AdamW(rest, lr=3e-3, weight_decay=0.05, betas=(0.9, 0.95))]


def gpt(vocab, parts, **kw):
    return GPT(vocab, DIM, LAYERS, HEADS, 128, **kw)


def gpt2(vocab, parts):
    return gpt(vocab, parts, attn=lambda i: parts("c3_window").SlidingWindowAttention(DIM, DIM, HEADS))


def llama3(vocab, parts):
    b2 = parts("b2_block")
    return gpt(vocab, parts, attn=lambda i: parts("b4_gqa").GroupedQueryAttention(DIM, DIM, HEADS, 2),
               ff=lambda i: b2.FeedForward(DIM, 512), norm=b2.RMSNorm)


def deepseek(vocab, parts):
    b2 = parts("b2_block")
    return init_mla(gpt(vocab, parts, attn=lambda i: parts("c1_mla").MultiHeadLatentAttention(DIM, DIM, HEADS, 64),
               ff=lambda i: b2.FeedForward(DIM, 512) if i == 0 else parts("c2_moe").MoEFeedForward(DIM, 160, 4, 2), norm=b2.RMSNorm))


def gemma3(vocab, parts):
    b2, c3 = parts("b2_block"), parts("c3_window")
    return gpt(vocab, parts, attn=lambda i: c3.SlidingWindowAttention(DIM, DIM, HEADS, None if c3.is_global(i, 3) else 12),
               ff=lambda i: FeedForward(DIM, 768), norm=b2.RMSNorm)


def qwen3next(vocab, parts):
    b2 = parts("b2_block")
    return gpt(vocab, parts, attn=lambda i: parts("b4_gqa").GroupedQueryAttention(DIM, DIM, HEADS, 2) if i == 3
               else parts("c5_deltanet").GatedDeltaNet(DIM, DIM, HEADS), ff=lambda i: b2.FeedForward(DIM, 512), norm=b2.RMSNorm)


# name, builder, optimizer, aux loss weight, one-line description, missions used
RIVALS = [
    ("mini GPT-2", gpt2, adamw, 0.0, "full attention, GELU, LayerNorm, AdamW", ["c3_window"]),
    ("mini Llama 3", llama3, adamw, 0.0, "GQA 8:2, SwiGLU, RMSNorm, AdamW", ["b2_block", "b4_gqa"]),
    ("mini DeepSeek V3", deepseek, adamw, 0.01, "MLA latent 64, 1 dense + 3 MoE layers, AdamW", ["b2_block", "c1_mla", "c2_moe"]),
    ("mini Gemma 3", gemma3, adamw, 0.0, "3 window-12 layers + 1 global, GELU, AdamW", ["b2_block", "c3_window"]),
    ("mini Qwen3-Next", qwen3next, adamw, 0.0, "3 DeltaNet + 1 GQA, SwiGLU, AdamW", ["b2_block", "b4_gqa", "c5_deltanet"]),
    ("mini Kimi K2", deepseek, "muon", 0.01, "MLA + MoE as above, trained with Muon", ["b2_block", "c1_mla", "c2_moe", "c6_muon"]),
]
