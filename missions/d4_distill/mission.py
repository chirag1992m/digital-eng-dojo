META = dict(
    act=4, n=4, year=2025, title="Copy the doubt", tag="Distillation: hard, soft, on-policy",
    minutes=20, concepts=["distill"], models="DeepSeek-R1-Distill, Qwen3 small sizes, MiMo-V2-Flash",
    brief="""
A 3.2M-parameter teacher, a 0.43M student, and only 30,000 characters of text to transfer on. What should the student learn from?

- **Hard labels**: the character that was written. That is ordinary training, and also what "distillation" means when you only have another model's outputs.
- **Forward KL**: the teacher's whole distribution at each position. It needs the logits, but one character of text now carries a full row of probabilities.
- **On-policy, reverse KL**: the *student* writes, the teacher grades every token of it.

Write the three losses. The two KLs differ by who supplies the weights, and they behave very differently. Mind the reduction: mean over tokens, sum over the vocabulary.
""",
    refs=[dict(repo="reasoning-from-scratch", path="reasoning_from_scratch/ch08.py", symbol="def compute_example_loss(", note="Chapter 8 distils with hard labels from DeepSeek-R1 outputs, prompt masked. The two KL losses here go beyond the book.")],
    reads=[dict(t="Distilling the Knowledge in a Neural Network (Hinton et al.)", u="https://arxiv.org/abs/1503.02531"),
           dict(t="On-Policy Distillation (Agarwal et al., GKD)", u="https://arxiv.org/abs/2306.13649")],
    hints=["Work with `log_softmax` on both sides. KL(p || q) = Σ p · (log p − log q).",
           "`F.kl_div(..., reduction='batchmean')` divides by the first dimension only. With (b, t, vocab) you want `.sum(-1).mean()`.",
           "Temperature divides **both** logits. Softening shrinks gradients by about 1/T², hence the factor T²."],
    predict=[dict(id="soft", q="Same text, same steps. By how many nats does forward KL beat hard labels on held-out text? (Hard labels get early stopping. The teacher itself is at about 1.5.)", lo=0, hi=1.0, step=0.01, start=0.1, tol=0.3, unit="nats"),
             dict(id="policy", q="We continue the forward-KL student for 200 on-policy steps. By how much does the teacher's loss on the **student's own samples** fall? (Before: about 2.2. The teacher's own samples: 1.3.)", lo=0, hi=0.9, step=0.01, start=0.1, tol=0.3, unit="nats")],
    knobs=[dict(id="temperature", label="Temperature of forward KL", options=[1.0, 2.0, 4.0], default=1.0),
           dict(id="kchars", label="Transfer text (thousand characters)", options=[10, 30, 100, 900], default=30)],
    goal="Forward KL beats hard labels by at least 0.05 nats on the same text.",
    debrief="""
With little text, hard labels overfit: the held-out loss turns around in the middle of the run. The same text with the teacher's distribution keeps improving, because each position also says which *other* characters were reasonable. Set the transfer text to 900 thousand characters and most of the advantage goes away. Soft targets are above all a way to get more out of each token.

The student still has a second problem: it was trained on text written by others, and at sampling time it lands in contexts it made itself. On-policy distillation trains exactly there. The teacher's loss on student samples falls by about 0.35 nats, against about 0.1 for the control, which spent the same extra steps on more forward KL.

Reverse KL has a price. It punishes the student for anything the teacher finds unlikely, but not for what it leaves out. So the entropy chart shows a narrower student after the on-policy phase. For a small model that cannot cover everything, dropping modes is often the better failure.

This is a character model, and its teacher is far from good. The ranking of the methods is the point here, not the size of the gaps.
""")
