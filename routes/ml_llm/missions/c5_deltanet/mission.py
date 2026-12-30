META = dict(
    act=3, n=5, year=2025, title="Memory that never grows", tag="Gated DeltaNet",
    minutes=20, concepts=["gated_deltanet"], models="Qwen3-Next, Qwen3.5, Kimi Linear, Kimi K3",
    brief="""
Drop softmax and attention becomes a fixed-size associative memory: one matrix `S` per head that you write into with outer products and read with `S @ q`. Its memory never grows with context length — there is no KV cache.

A plain additive sum `S ← S + v kᵀ` cannot update a stored key: writing a second value for the same key returns the *sum* of both. **Gated DeltaNet** fixes this with two per-head gates (`alpha` for forgetting, `beta` for write strength) and the **delta rule**: read what `S` already predicts for `k_t`, and write only the error.

### Formula

```math
Per token t = 0, ..., T−1 (strictly in this order):
  1. Decay:  S   ← α_t · S
  2. Error:  e_t = v_t − S k_t                 (if self.delta else v_t)
  3. Write:  S   ← S + β_t · (e_t ⊗ k_t)       = S + (β_t · e_t) k_tᵀ
  4. Read:   y_t = S q_t
```

**Why keys must be unit-norm (`k_tᵀ k_t = 1`):** when `α_t = 1` and `β_t = 1`, querying the newly written key gives:

```math
S_new k_t = (S + (v_t − S k_t) k_tᵀ) k_t
          = S k_t + (v_t − S k_t) (k_tᵀ k_t)
          = S k_t + (v_t − S k_t) · 1 = v_t
```

Without L2-normalisation (`F.normalize` in `forward`), `S k_t` would not cancel cleanly. The step size `β_t ∈ (0, 1)` controls how strongly the new value overwrites the old one (`β_t = 0`: ignore, `β_t = 0.5`: halfway blend, `β_t = 1`: exact overwrite).

### Shapes

- Inputs to `scan`: `q, k, v` `(b, heads, t, d)`; `alpha, beta` `(b, heads, t)`; initial `S` `(b, heads, d, d)` (rows = value dim, cols = key dim).
- After `unbind(2)` at each step: `q_t, k_t, v_t` have shape `(b, heads, d)`, and `a, w` (`alpha_t, beta_t`) have shape `(b, heads)`.
- Broadcasts: `a[..., None, None]` → `(b, heads, 1, 1)`; `(S @ k_t[..., None])[..., 0]` → `(b, heads, d)`; `(w[..., None] * e_t)[..., None] * k_t[..., None, :]` → `(b, heads, d, d)`.
- Note: `forward` already handles `self.decay=False` by setting `alpha = 1`, whereas `scan` must check `self.delta`.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch04/08_deltanet/README.md", symbol="class GatedDeltaNet", note="The full layer with his explanation. Here `beta` is one number per head, as in the DeltaNet paper, not one per channel, and the decay starts near 1.")],
    reads=[
          dict(t='Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al., 2024)', u='https://arxiv.org/abs/2412.06464', paper=True),
          dict(t='Parallelizing Linear Transformers with the Delta Rule over Sequence Length (Yang et al., 2024)', u='https://arxiv.org/abs/2406.06484', paper=True),
          dict(t='Gallery: hybrid attention', u='https://sebastianraschka.com/llm-architecture-gallery/hybrid-attention/'),
          dict(t='From Full to Hybrid Attention in LLMs', u='https://sebastianraschka.com/blog/2026/full-to-hybrid-attention.html'),
          dict(t='Beyond Standard LLMs', u='https://magazine.sebastianraschka.com/p/beyond-standard-llms'),
    ],
    hints=["`S` has shape `(b, heads, head_dim, head_dim)`: rows are value dimensions, columns are key dimensions. Reading is `S @ q_t[..., None]`.",
           "Prediction for the current key: `(S @ k_t[..., None])[..., 0]`, **after** the decay. Correction: `v_t - prediction`.",
           "The write is an outer product: `S = S + (beta_t[..., None] * correction)[..., None] * k_t[..., None, :]`. Read after writing, so a token can see itself."],
    predict=[dict(id="speed", q="One new token, attention with a KV cache against your recurrent state. How many times slower is **attention** when 65,536 tokens are already in context than when 256 are? (Measured here, batch 8. Your state costs the same at any length.)", lo=1, hi=300, step=1, start=100, tol=4, log=True, unit="×"),
             dict(id="additive", q="48 keys are written again and again; each question asks for the **latest** value (8 options, guessing 12.5%). Softmax attention gets above 90%. What does the state reach without the delta rule and without decay?", lo=0, hi=100, step=1, start=60, tol=30, unit="%")],
    knobs=[dict(id="head_dim", label="State size per head", options=[8, 16, 32], default=16)],
    goal="With 48 keys, the delta rule is at least 30 points better than the plain sum.",
    debrief="""
**Cost.** Attention has to read every cached token for each new one, so its time grows with the context. It stays flat at first, where fixed overhead dominates, then becomes a straight line. The recurrent state does the same work at token 300 and at token 65,000. Its memory is one small matrix per head.

**Quality.** The plain sum cannot replace a value. It can only add the new one on top, so with many keys in use it drops to nearly guessing. The delta rule subtracts the old entry first and keeps up with softmax attention on this task.

**The limit.** A state of `d × d` has room for about `d` independent keys per head. Choose a state size of 8 and push towards 64 keys to feel it. Softmax attention has no such ceiling, because it keeps everything. That is why nobody at the top ships a purely linear stack: Qwen3-Next, Qwen3.5 and Kimi Linear all keep one attention layer in four.

Training is the other cost. Your loop is the right way to *generate*, one token at a time. For training it is hopeless on a GPU. We used an equivalent triangular solve, and your loop was checked against it first.
"""
)
