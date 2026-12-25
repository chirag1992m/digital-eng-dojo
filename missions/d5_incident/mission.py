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

Run the experiment as it is, read the curves, commit to a diagnosis, then fix the code. The healthy run is drawn next to yours.
""",
    refs=[dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch06.py", symbol="def sequence_logprob(", note="A correct version for one sequence.")],
    reads=[dict(t="The State of Reinforcement Learning for LLM Reasoning", u="https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training")],
    hints=["If the sign were wrong, accuracy would crash within a few steps. This is slower: the updates are mostly **noise**. What are they computed from?",
           "Take a 3-token sequence and write down which row of `logits` produced `tokens[1]`. Compare it with the row that the code reads.",
           "For the second bug: a rollout has about 12 generated tokens in 40 positions. Which of those positions did the model choose?"],
    predict=[dict(id="cause", q="Which fault explains why accuracy drifts down and never improves?", options=Q)],
    debrief="""
**Bug 1, the shift.** `log_softmax(logits)[:, 1:]` gathered at `tokens[:, 1:]` has the right shape, runs, and reads the distribution *after* each token was already seen. The gradient then teaches the model to repeat or avoid the token it has just produced. It is noise as far as the actual choice is concerned. That is why accuracy drifts and does not crash, as it would with a flipped sign. Remove only the mask bug and the noise gets louder: we measured 18% after 80 steps.

A one-line check catches it: before the first update, `exp(logp)` averaged over generated tokens must match the sampling probability you recorded. Better: store the log-probs at sampling time and compare.

**Bug 2, the mask.** `objective.mean()` also averages over the prompt and the padding. The prompt tokens were not the model's choice, so they add only noise, and the divisor is about three times too large. With only this bug the same 80 steps reach about 73% in place of 97%. It looks like a tuning problem, which is the worst kind of bug.

We also tried normalising advantages over the **whole batch**, a mistake often warned about. In this task it did no harm, because all prompts are equally hard. It hurts when easy and hard prompts share a batch: the easy ones then always look above average.
""")
