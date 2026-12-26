META = dict(
    act=5, n=1, year=2022, title="Ask it 32 times", tag="Top-p and self-consistency",
    minutes=15, concepts=["sampling"], models="Every served model; o1-style best-of-N",
    brief="""
You can buy accuracy at inference: sample several answers and take the majority. It only works if the samples differ, so temperature stops being a style setting and becomes a dial you tune.

### Formula

```math
1. Temperature scaling:
   p_i = softmax(z / T)_i = exp(z_i / T) / Σ_j exp(z_j / T)

2. Top-p (nucleus) filtering on descending sorted probabilities p_(0) ≥ p_(1) ≥ …:
   before_k = (Σ_{j=0..k} p_(j)) − p_(k) = Σ_{j < k} p_(j)    (exclusive prefix mass)
   keep_k   = (k == 0)  or  (before_k < top_p)                (includes crossing token)
   p̃_i      = (p_i · 1[i ∈ keep]) / Σ_{j ∈ keep} p_j         (scattered back to vocab order)

3. Sequence-level majority vote over parsed answers A = [a ∈ answers : a is not None]:
   â = argmax_{v ∈ A} count(v, A)                             (ties → earliest seen; None if A empty)
```

### Shapes & Edge Cases

- `scale_logits(logits, temperature)`: `(b, vocab)` → `(b, vocab)`.
- `top_p_filter(probas, top_p)`: `(b, vocab)` → `(b, vocab)` with rows summing to `1`. Always set `keep[:, 0] = True` so `top_p = 0.0` keeps the top token instead of dividing `0 / 0`; `scatter(1, sorted_idx, kept)` restores original vocabulary indices.
- `majority_vote(answers)`: list of `int | None` → `int | None`. Drop `None`s before counting; `Counter.most_common(1)` preserves first-seen order on ties.

The experiment samples the adding model from "Pay for answers" (before RL) 32 times per problem at five temperatures. The checker only parses the last number of each answer.
""",
    refs=[dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch04.py", symbol="def top_p_filter(", note="`prefix < top_p` with `prefix` the mass before the token: this is the detail."),
          dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch04.py", symbol="def self_consistency_vote(", note="The full loop on Qwen3 with MATH problems.")],
    reads=[
          dict(t='The Curious Case of Neural Text Degeneration (Holtzman et al., 2019 — Top-p / nucleus sampling)', u='https://arxiv.org/abs/1904.09751', paper=True),
          dict(t='Self-Consistency Improves Chain of Thought Reasoning in Language Models (Wang et al., 2022)', u='https://arxiv.org/abs/2203.11171', paper=True),
          dict(t='Categories of Inference-Time Scaling for Improved LLM Reasoning', u='https://magazine.sebastianraschka.com/p/categories-of-inference-time-scaling'),
    ],
    hints=["Temperature divides the **logits**, before the softmax.",
           "Compute the mass in front of each sorted token: `cumsum - p`. Keep the token if that is below `top_p`. Then `scatter` back with `sorted_idx` and renormalise.",
           "`Counter.most_common` keeps insertion order for ties. Drop the `None`s first."],
    predict=[dict(id="v8", q="At temperature 1, one sample is right about 46% of the time. What does a majority vote over **8** samples reach?", lo=40, hi=100, step=1, start=55, tol=25, unit="%"),
             dict(id="hot", q="At temperature **2**, one sample is right about 10% of the time. What does a vote over 32 reach?", lo=0, hi=100, step=1, start=10, tol=30, unit="%")],
    knobs=[dict(id="top_p", label="Top-p", options=[1.0, 0.95, 0.9, 0.8], default=1.0),
           dict(id="problems", label="Problems", options=[100, 300, 600], default=300)],
    goal="A vote of 32 beats a single sample by 30 points at temperature 1.",
    debrief="""
A vote does not need a model that is right most of the time. It needs the right answer to be **more common than any single wrong one**. At temperature 2 only one sample in ten is right, yet the vote gets about a third: wrong answers scatter, right ones pile up.

Two samples are no better than one. With two answers there is no majority to find.

Look at the agreement chart. When few samples agree, the vote is much less reliable. You get a confidence score for free, and many systems use it to decide when to spend more samples.

**Now the catch.** One greedy pass scores about 99% here. In this toy model the errors are nearly pure sampling noise, so the vote recovers what greedy decoding knew already. In a real LLM, errors are correlated: a wrong idea comes back in many samples, and voting levels off below 100%. The same goes for `top_p`: set it to 0.9 and rerun, and a single sample improves by itself, because the slips live in the tail.
""")
