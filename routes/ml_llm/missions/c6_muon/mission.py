META = dict(
    act=3, n=6, year=2025, title="Straighten the update", tag="Muon",
    minutes=18, concepts=["muon"], models="Kimi K2, GLM-4.5, INTELLECT-3",
    brief="""
AdamW rescales every weight *entry* independently; it cannot see that a 2-D weight matrix's gradient concentrates along a handful of dominant singular directions. **Muon** (MomentUm Orthogonalized by Newton-Schulz) replaces the momentum matrix with a nearly orthogonal matrix pointing in the same singular directions, giving every useful direction a comparable step.

Computing an SVD per step is too slow, so Muon uses an odd quintic **Newton-Schulz** iteration that lifts every singular value toward `1` with pure matrix multiplications.

### Formula

```math
1. Newton-Schulz orthogonalisation (a = 3.4445, b = −4.7750, c = 2.0315):
   If rows > cols: transpose X so A = X Xᵀ uses the smaller dimension (transpose back at end)
   X ← X / (‖X‖_F + 1e−7)               # Frobenius norm ≥ σ_max ⇒ all σ_i ∈ [0, 1]
   Repeat `steps` times:
     A = X Xᵀ
     X ← a X + (b A + c A²) X

   Why it works (SVD derivation, X = U Σ Vᵀ):
     A = U Σ² Uᵀ,  A X = U Σ³ Vᵀ,  A² X = U Σ⁵ Vᵀ
     ⇒ a X + (b A + c A²) X = U · p(Σ) · Vᵀ,   p(s) = a s + b s³ + c s⁵
     U and V stay untouched while every singular value is mapped toward ~1.

2. Nesterov EMA momentum (buf starts at 0):
   buf    ← μ · buf + (1 − μ) · g        # buf.lerp_(p.grad, 1 − mu)
   update = (1 − μ) · g + μ · buf        # p.grad.lerp(buf, mu)
   update = newton_schulz(update, ns_steps)

3. Decoupled weight decay (before the step):
   p ← p · (1 − lr · weight_decay)

4. Aspect-ratio RMS update (rows, cols = p.shape):
   p ← p − lr · √max(1, rows / cols) · update
```

### Parameter Split (`split_params`)

- **Muon:** hidden 2-D weight matrices only — `p.ndim == 2 and "emb" not in name and "head" not in name` (attention projections, MLP weights inside transformer blocks).
- **AdamW:** embeddings (`tok_emb`, `pos_emb`), the output head (`out_head`), norms, and 1-D biases. Token embeddings receive sparse row updates and 1-D scales have no matrix directions to orthogonalise.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch05/18_muon/gpt_train_muon.py", symbol="def create_muon_optimizers", note="He uses torch.optim.Muon with the same split of the parameters. You write the optimiser behind it.")],
    reads=[
          dict(t='Muon: An optimizer for hidden layers in neural networks (Jordan et al., 2024 — original introduction)', u='https://kellerjordan.github.io/posts/muon/', paper=True),
          dict(t='Muon is Scalable for LLM Training (Liu et al., 2025 — Moonlight)', u='https://arxiv.org/abs/2502.16982', paper=True),
          dict(t='Kimi K2: Open Agentic Intelligence (Kimi Team, 2025)', u='https://arxiv.org/abs/2507.20534', paper=True),
          dict(t='LLMs-from-scratch: Muon bonus material', u='https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/18_muon'),
    ],
    hints=["Divide by the Frobenius norm first. It is never smaller than the largest singular value, so it is a safe and cheap bound.",
           "One iteration: `A = X @ X.T; X = a*X + b*A@X + c*A@A@X`. Transpose tall matrices first, so that `A` is the smaller square.",
           "Nesterov: `buf.lerp_(grad, 1 - mu)`, then `update = grad.lerp(buf, mu)`. Weight decay multiplies the weights before the update. The step is `lr * sqrt(max(1, rows / cols))`."],
    predict=[dict(id="gain", q="500 steps, each optimiser at the best of three learning rates. How much lower is Muon's validation loss? (AdamW lands near 1.65.)", lo=-0.1, hi=0.5, step=0.005, start=0.02, tol=0.12, unit="nats"),
             dict(id="energy", q="Take the raw gradient of one 256×256 projection matrix during training. What share of its energy (squared singular values) sits in the top 10 of 256 directions?", lo=0, hi=100, step=1, start=10, tol=30, unit="%")],
    knobs=[dict(id="ns_steps", label="Newton-Schulz steps", options=[1, 3, 5], default=5)],
    goal="Muon beats the best AdamW run by at least 0.05 nats.",
    debrief="""
Around 0.15 nats at the same number of steps is a large gap. It is about as much as doubling the training time gives AdamW here.

The last chart shows why. In the raw gradient, about 70% of the energy sits in 10 of 256 directions. A plain step spends itself there and leaves the rest of the matrix almost untouched. After Newton-Schulz all directions have a similar size. The values scatter around 1 rather than hit it, and that is by design: the coefficients are chosen to lift tiny singular values quickly, not to converge.

Try 1 iteration instead of 5. If one step were enough, you would not need the polynomial.

Costs to know about. Muon does extra matrix products for every hidden matrix at every step. That matters less with large batches, since the cost does not grow with the batch. At Kimi K2 scale the attention logits blew up, so Moonshot added **MuonClip**, which rescales the query and key matrices when their logits pass a limit.
"""
)
