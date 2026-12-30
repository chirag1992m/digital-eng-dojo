META = dict(
    act=1, n=2, year=2017, title="Causal attention", tag="Multi-head attention",
    minutes=12, concepts=["mha"], models="GPT-2 XL, OLMo 2 7B",
    brief="""
Every later mission in this route modifies this exact attention class. Write it cleanly from scratch: project `Q, K, V`, split into heads, score, **mask the future**, scale, softmax, mix values, merge heads, and apply `out_proj`.

### Formula

```math
Q = X W_Q,   K = X W_K,   V = X W_V

Attn(Q, K, V) = softmax((Q Kᵀ + M) / √d_head) V
MHA(X)        = Concat(head_1, ..., head_H) W_O

where M[i, j] = -∞  if j > i  else  0   (causal mask)
```

If entries of `q` and `k` have unit variance, `Var(q · k) = d_head`. Dividing by `√d_head` (not `√d_out`) keeps pre-softmax variance near 1 so softmax does not saturate into a near-one-hot argmax.

### Shapes & Mask Contract

```math
x:               (b, T, d_in)
Q, K, V split:   (b, H, T, d_head)      where d_head = d_out // H
scores, weights: (b, H, T, T)
context:         (b, H, T, d_head)  →  .transpose(1, 2).reshape(b, T, d_out)
output:          (b, T, d_out)
```

`self.mask` is registered as a float buffer with `1` **above** the diagonal (`j > i`). Slice and cast it via `self.mask[:T, :T].bool()` where **`True` means block** (`masked_fill(mask, -torch.inf)`). A mask off by one still trains—and its loss looks *better* than it should. The experiment shows why.
""",
    refs=[dict(repo="LLMs-from-scratch", path="pkg/llms_from_scratch/ch03.py", symbol="class MultiHeadAttention(", note="Chapter 3. The class you are rewriting.")],
    reads=[
          dict(t='Attention Is All You Need (Vaswani et al., 2017)', u='https://arxiv.org/abs/1706.03762', paper=True),
          dict(t='A Visual Guide to Attention Variants in Modern LLMs', u='https://magazine.sebastianraschka.com/p/visual-attention-variants'),
    ],
    hints=["Shapes: `(b, t, d_out)` → `.view(b, t, num_heads, head_dim)` → `.transpose(1, 2)`. Do it for queries, keys and values.",
           "`self.mask` is 1 **above** the diagonal. Fill those scores with `-torch.inf` before the softmax, not after.",
           "Scale by `head_dim ** 0.5`, not `d_out ** 0.5`. Undo the transpose before you merge: `.transpose(1, 2).reshape(b, t, d_out)`."],
    predict=[dict(id="leak", q="We train a second model whose mask lets each token see **one** token ahead. After the same number of steps, what is its validation loss? (Your causal model reaches about 1.6. Random guessing is 4.17.)", lo=0.0, hi=2.0, step=0.01, start=1.0, tol=0.35, unit="nats")],
    knobs=[dict(id="n_heads", label="Heads", options=[1, 2, 4, 8, 16], default=8)],
    goal="Your causal model gets below 1.75 validation loss.",
    debrief="""
The leaky model never learned the language. It learned to **copy**: the answer to position *t* is the input at *t+1*, one attention hop away. Its validation loss is honest arithmetic on a dishonest task, which is why held-out data does not catch this bug. Generation does: at sampling time there is no next token to copy, so the text is noise.

Rule of thumb: a character model on this data that drops far below 1.4 this quickly is leaking, not learning.

The number of heads barely matters here. Parameters and compute are the same for 1 or 16 heads; only the shape of the subspaces changes.
""")
