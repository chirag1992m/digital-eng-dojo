Q = ["Advantages are normalised over the wrong rollouts",
     "Log-probs are read one position too late",
     "The loss has the wrong sign",
     "The clip range is too tight to learn",
     "The learning rate is too high"]
META = dict(
    act=4, n=5, year=2025, title="Eighty steps of nothing", tag="Debug a GRPO job", kind="incident", run_any=True,
    minutes=15, concepts=["grpo"], models="Any RL run, sooner or later",
    brief="""
**Page, 02:40.** The nightly GRPO job on the adding model has been running for 80 steps. No errors, no NaN, gradients look normal. A healthy run would be above 90% by now. This one started at 45% and has been drifting slowly **down**.

The rewards are right: they come from the same checker as in "Pay for answers". Generation is right too. The bug is in the file on the right. Actually, there are **two**. One stops all learning. The other only makes it slow, so you will not see it until the first is gone.

### Shapes

- `group_advantages(rewards, group_size)`: `(num_prompts * group_size,)` → same shape.
- `token_logprobs(logits, tokens)`: `logits` `(b, t, vocab)`, `tokens` `(b, t)` → `(b, t - 1)`.
- `grpo_loss(logp, old_logp, advantages, gen_mask, clip=0.2)`: `logp`, `old_logp`, `gen_mask` `(b, t - 1)`, `advantages` `(b,)` → scalar loss.

Run the experiment as it is, read the curves, commit to a diagnosis, then fix the code. The healthy run is drawn next to yours.
""",
    refs=[dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch06.py", symbol="def sequence_logprob(", note="A correct version for one sequence.")],
    reads=[
          dict(t='DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (Shao et al., 2024 — GRPO)', u='https://arxiv.org/abs/2402.03300', paper=True),
          dict(t='The State of Reinforcement Learning for LLM Reasoning', u='https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training'),
    ],
    hints=["If the sign were wrong, accuracy would crash within a few steps. This is slower: the updates are mostly **noise**. What are they computed from?",
           "Take a 3-token sequence and write down which row of `logits` produced `tokens[1]`. Compare it with the row that the code reads.",
           "For the second bug: a rollout has about 12 generated tokens in 40 positions. Which of those positions did the model choose?"],
    predict=[dict(id="cause", q="Which fault explains why accuracy drifts down and never improves?", options=Q)],
    debrief="""
### Root-Cause Analysis

```math
Bug 1 (off-by-one shift):
  Broken:  log_softmax(logits)[:, 1:]  gathered at tokens[:, 1:]   → P(tok[t] | tok[:t+1]) ≈ 0.002 (repetition!)
  Fixed:   log_softmax(logits[:, :-1]) gathered at tokens[:, 1:]   → P(tok[t] | tok[:t])   ≈ 0.45  (actual choice)

Bug 2 (unmasked mean & gradient dilution):
  Broken:  L = −(1 / (b · (t − 1))) Σ obj           (dilutes gen grad by T_gen / (t − 1) ≈ 12/40 = 0.30× + prompt/pad noise)
  Fixed:   L = − Σ (obj · gen_mask) / Σ gen_mask    (100% of gradient on generated tokens only)
```

**Bug 1, the shift.** `log_softmax(logits)[:, 1:]` gathered at `tokens[:, 1:]` has the right shape `(b, t - 1)`, runs without error, and reads the distribution *after* each token was already seen. For example, on `2+3=5.`, instead of reading `P('5' | '2+3=') ≈ 0.45`, it reads `P('5' | '2+3=5') ≈ 0.002`—the probability of repeating a digit the model just wrote. The gradient is pure noise relative to the real choice, so accuracy drifts slowly down rather than crashing as it would with a flipped sign. Remove only the mask bug and the noise gets louder: we measured 18% after 80 steps.

A one-line check catches it: before the first update, `exp(logp)` averaged over generated tokens must match the sampling probability you recorded. Better: store the log-probs at sampling time and assert equality.

**Bug 2, the mask.** `objective.mean()` averages over the entire sequence—prompt and padding included. Every prompt/pad token receives a spurious update while each generated token's gradient is diluted by `T_gen / T` (about `12 / 40 ≈ 0.3×`). With only this bug the same 80 steps reach about 73% instead of 97%. It looks like a hyperparameter problem, which makes it the harder bug to catch.

We also tried normalising advantages over the **whole batch**, a mistake often warned about. In this task it did no harm, because all prompts are equally hard. It hurts when easy and hard prompts share a batch: the easy ones then always look above average.
""")
