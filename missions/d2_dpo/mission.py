META = dict(
    act=4, n=2, year=2023, title="Better, not good", tag="Direct preference optimisation",
    minutes=20, concepts=["dpo"], models="Zephyr, Tulu 3, OLMo 2, SmolLM3",
    brief="""
You have pairs: same prompt, two answers, one preferred. DPO turns the pair into a classification loss on log-probabilities, with a frozen copy of the model as the reference.

The preference here can be counted: of two samples from the Shakespeare model, prefer the one with **more line breaks**. So we can check whether the model does what was asked, and what it broke on the way.

Write `compute_logprobs` (aligned, masked, **summed** over the answer) and the loss. Then the experiment sweeps `beta`.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb", symbol="def compute_dpo_loss(", note="The loss."),
          dict(repo="LLMs-from-scratch", path="ch07/04_preference-tuning-with-dpo/dpo-from-scratch.ipynb", symbol="def compute_logprobs(", note="This version averages per token; the paper and this mission sum. With 64-token answers that makes the same beta act 64 times weaker.")],
    reads=[dict(t="LLM Training: RLHF and Its Alternatives", u="https://magazine.sebastianraschka.com/p/llm-training-rlhf-and-its-alternatives"),
           dict(t="How Good Are the Latest Open LLMs? And Is DPO Better Than PPO?", u="https://magazine.sebastianraschka.com/p/how-good-are-the-latest-open-llms"),
           dict(t="DPO (Rafailov et al.)", u="https://arxiv.org/abs/2305.18290")],
    hints=["`logits[:, :-1]` with `labels[:, 1:]`, and shift the mask the same way as the labels.",
           "`logits = (model_chosen - model_rejected) - (ref_chosen - ref_rejected)`; `loss = -logsigmoid(beta * logits).mean()`.",
           "Implicit reward: `model_x - ref_x`, detached. Both should be logged separately. Their difference alone hides what happens."],
    predict=[dict(id="chosen", q="With beta = 0.1, the model learns to prefer the chosen answers. What happens to the log-prob of the **chosen** answers themselves?", options=["rises", "stays about the same", "falls"]),
             dict(id="damage", q="After 160 steps with beta = 0.1, what is the model's loss on held-out Shakespeare? (Before: 1.51. Uniform guessing: 4.17.)", lo=1.5, hi=8, step=0.05, start=1.6, tol=2.5, unit="nats")],
    knobs=[dict(id="steps", label="Steps", options=[80, 160, 320], default=160)],
    goal="At beta 0.1, the model writes at least twice as many line breaks as before.",
    debrief="""
The loss only sees the **difference** between two log-probs. It is satisfied when rejected falls faster than chosen, and that is what happened: both fell, by more than 100 nats per answer. The probability went to text that is in neither column. If you only log the DPO loss or the margin, this looks like a perfect run.

`beta` is the leash. The gradient of a pair fades once `beta × margin` is a few nats, so a small beta keeps pushing until the margin is enormous. In this run beta 1.0 raised the line breaks to about 2.5 times the base rate and hardly hurt the model. Beta 0.1 got a bit more of the preference and a model worse than its starting point by over 2 nats. Beta 0.01 destroyed it.

Do not copy the value 1.0. The scale depends on answer length, on sum versus mean, on the learning rate and on the number of steps. What transfers: log chosen and rejected separately, and keep an eye on an unrelated held-out loss.

This is a small character model with an easy, dense preference, so it reaches the bad regime within seconds. In large models the same drift is slower, and some recipes mix in an SFT loss on the chosen answers to stop it.
""")
