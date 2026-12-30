META = dict(
    act=4, n=3, year=2024, title="Pay for answers", tag="GRPO with verifiable rewards",
    minutes=25, concepts=["grpo"], models="DeepSeek R1, Antares 1B, INTELLECT-3",
    brief="""
The model below adds four numbers and writes its running totals: `37+48+15+92=85,100,192.` It was trained on worked examples that contain slips, so it knows the method but, sampled at temperature 1, it is right less than half the time.

You have a checker. No labels, no critic network. GRPO samples a **group** of `G` answers per prompt and uses each group's own mean and spread as the baseline. Rollouts of the same prompt sit adjacent in the batch.

### Formula

```math
1. Group-relative advantages (unbiased sample std, denominator G − 1):
   μ_g   = (1 / G) Σ_{i=1..G} r_{g,i}
   σ_g   = √( (1 / (G − 1)) Σ_{i=1..G} (r_{g,i} − μ_g)² )
   A_{g,i} = (r_{g,i} − μ_g) / (σ_g + 10⁻⁴)

2. Autoregressive token log-probabilities (position j predicts token j + 1):
   logp[b, j] = log_softmax(logits[b, j])[tokens[b, j + 1]]     for j = 0 .. t − 2

3. Clipped GRPO surrogate loss (averaged over generated tokens only):
   ρ_{b,j}   = exp(logp_{b,j} − stopgrad(old_logp_{b,j}))
   obj_{b,j} = min( ρ_{b,j} · A_b,  clip(ρ_{b,j}, 1 − ε, 1 + ε) · A_b )
   L_GRPO    = − Σ_{b,j} (obj_{b,j} · gen_mask_{b,j}) / Σ_{b,j} gen_mask_{b,j}
```

### Shapes & Contracts

- `group_advantages(rewards, group_size)`: `rewards` `(num_prompts * G,)` → reshape `(-1, G)` → return `(num_prompts * G,)`. Use **unbiased std (`G - 1`**, PyTorch's default `r.std(dim=1, keepdim=True)`) plus `1e-4` so equal-reward groups yield `0` instead of `NaN`.
- `token_logprobs(logits, tokens)`: `logits` `(b, t, vocab)`, `tokens` `(b, t)` → `(b, t - 1)`.
- `grpo_loss(logp, old_logp, advantages, gen_mask, clip=0.2)`: `logp`, `old_logp`, `gen_mask` are `(b, t - 1)`; **`advantages` has shape `(b,)`** and broadcasts across time via `.unsqueeze(1)`. Call **`.detach()` on both `old_logp` and `advantages`** so gradients flow only through `logp`.

The experiment trains two copies with your code. One is paid for exact answers. The other has a reward somebody thought would "encourage reasoning".
""",
    refs=[dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch06.py", symbol="def compute_grpo_loss(", note="One prompt at a time, plain policy gradient on the summed log-prob. You write the batched version."),
          dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch06.py", symbol="def sequence_logprob(", note="Note the shift: logprobs[:-1] against token_ids[1:], then prompt_len - 1."),
          dict(repo="reasoning-from-scratch", path="ch07/03_rlvr_grpo_scripts_advanced/7_4_plus_clip_ratio.py", symbol="def compute_grpo_loss", note="Chapter 7 adds the clipped ratio, then KL and a format reward.")],
    reads=[
          dict(t='DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (Shao et al., 2024 — GRPO)', u='https://arxiv.org/abs/2402.03300', paper=True),
          dict(t='The State of Reinforcement Learning for LLM Reasoning', u='https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training'),
    ],
    hints=["`rewards.view(-1, group_size)` gives one row per prompt. Standardise with `dim=1, keepdim=True`, then flatten again.",
           "Logits at position t predict token t + 1: `log_softmax(logits[:, :-1])`, gathered at `tokens[:, 1:]`.",
           "`ratio = exp(logp - old_logp)`; objective is `min(ratio * A, clamp(ratio, 1 - clip, 1 + clip) * A)`; the loss is minus its mean over `gen_mask`."],
    predict=[dict(id="after", q="The base model is right about 45% of the time. After 80 GRPO steps of 512 rollouts with the **exact** reward, what is its held-out accuracy?", lo=40, hi=100, step=1, start=60, tol=25, unit="%"),
             dict(id="hacked", q="The second copy gets 1 for a right answer **plus 0.5 for every step it shows** (every comma). What is its real accuracy at the end?", lo=0, hi=100, step=1, start=70, tol=30, unit="%")],
    knobs=[dict(id="flaw", label="Flawed reward", options=["0.5 bonus per step shown", "within 10 counts as right"], default="0.5 bonus per step shown"),
           dict(id="group", label="Rollouts per prompt (512 in total)", options=[2, 4, 8, 16], default=8),
           dict(id="clip", label="Clip range", options=[0.1, 0.2, 10.0], default=0.2)],
    goal="At least 85% held-out accuracy with the exact reward.",
    debrief="""
**The exact reward works fast**, and look at the answers: the method did not change, the slips went away. RL sharpened something the model could already do. It had been right in nearly half its samples, so almost every group contained both a success and a failure. If the base model never succeeds, all rewards in a group are 0, all advantages are 0, and nothing happens.

**The bonus** first looks good. Then the policy finds that a comma pays 0.5 whether or not a number stands beside it. Mean reward climbs to many times the honest maximum of about 2, length runs into the limit, and accuracy falls to zero. The reward curve alone would have told you the run was going great. Watch length and drift from the start model: they move first.

Try the other flaw, a tolerant grader. It is less spectacular and more dangerous: nothing explodes, reward goes to nearly 1.0, and true accuracy stops several points below the honest run, because ±1 and ±10 slips are paid like right answers.

Two limits of this setup. The model has about 2 million parameters and the task is narrow. And 80 gentle steps hide how fragile this is: while building the mission we doubled the learning rate and took three passes per batch, and the honest run reached 95%, then collapsed to 18% by step 150. That is why chapter 7 adds a KL term.
""")
