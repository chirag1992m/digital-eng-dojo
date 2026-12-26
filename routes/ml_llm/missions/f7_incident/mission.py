CAUSE = "The model embedded the unmasked test labels during forward"
META = dict(
    act=6, n=7, kind="incident", run_any=True, year=2024, title="Ninety-nine percent on Friday", tag="Debug a tabular model",
    minutes=15, concepts=[], models="TabPFN, TabICL, and any batch-evaluated tabular pipeline",
    brief="""
**From the ML platform channel, Monday 09:05.**

> On Friday the new tabular in-context model hit 99% accuracy in our offline evaluation notebook. We deployed it over the weekend. In production—where customer labels are actually unknown—it is scoring right around 50% (coin flip). Even worse, replaying the same customer alone versus inside a batch changes its predicted probabilities.

Run the experiment first and compare the **offline notebook** curve against **production** serving. Then commit to a diagnosis, fix the file, and pass all four tests.

### Shapes

```math
scale_columns(x, n_train):       x (B, R, F) → (B, R, F)
table_mask(n_train, n_rows):     → (R, R) bool    (True = may attend)
TableModel.forward(x, y, n_tr):  x (B, R, F), y (B, R) → test logits (B, R − n_tr, classes)
```

There are **three** silent leakage bugs in this file. One explains the 99% → 50% cliff. The other two hide inside batch evaluation and only show up when serving single queries or outlier rows.
""",
    refs=[],
    reads=[
          dict(t='TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second (Hollmann et al., 2022)', u='https://arxiv.org/abs/2207.01848', paper=True),
    ],
    hints=["In `TableModel.forward`, `known` masks out the test labels—now check which variable is actually passed to `self.label(...)` on the next line.",
           "In `table_mask`, all `n_rows` can currently attend to all `n_rows`. A test row must read the training rows and itself, never another test row.",
           "In `scale_columns`, mean and std are computed over the whole table `x`. Restrict them to `x[:, :n_train]` so test rows cannot shift the scale."],
    predict=[dict(id="cause", q="Why did offline validation hit ~99% while production collapsed to guessing?", options=[
        "The encoder used a causal mask that hid the training rows",
        CAUSE,
        "The feature columns were shuffled between training and serving",
        "Weight decay zeroed out the classification head"])],
    knobs=[dict(id="outlier", label="Corrupted outlier magnitude in serving batch", options=[5, 50, 500], default=50)],
    debrief="""
### Formula

```math
1. Label-shortcut collapse:
   Offline:    h_i = Linear(z_i) + Embed(y_i)   ⇒  Head(h_i) ≈ y_i   (~99.5% accuracy)
   Production: h_i = Linear(z_i) + Embed("?")   ⇒  guessing           (~50.0% coin flip)
   Invariant:  max |f(x, y, n_tr) − f(x, y_flipped_test, n_tr)| == 0

2. Batch-coupled test attention (M = 1_(R × R) instead of 2×2 block-isolated):
   Attn(q) = Σ_{k ∈ train} α_{qk} V_k + α_{qq} V_q + Σ_{q' ≠ q} α_{qq'} V_{q'}
   Fix: M[n_tr:, n_tr:] = I  ⇒  single-row prediction == batched prediction

3. Cross-split scale collapse under one outlier of magnitude M (R total rows):
   σ_all ≈ √((1 / R) · M²) = M / √R
   Clean training rows z_i = (x_i − μ_all) / σ_all shrink by ~ √R / M → 0
   Fix: fit (μ, σ) on x[:, :n_train] only  ⇒  training z-scores are invariant to test queries
```

**Bug 1, the one-letter label leak.** `forward` carefully builds `known` with `known[:, n_train:] = self.classes`—and then passes `y` instead of `known` into `self.label(...)`. During training and offline validation, `y` holds the true labels, so the model learns to ignore the features entirely and copy the label embedding for ~99.5% accuracy. In production, real labels do not exist (they are replaced with the unknown token), so the model guesses blindly at ~50%.

A five-line unit test (`test_no_label_leak`) makes this impossible: overwrite `y[:, n_train:]` with random values and assert that the output logits change by **0.0**.

**Bug 2, test-to-test attention.** Returning an all-True mask lets test rows read each other. Predictions now depend on batch size and on which other queries happen to share a batch—a silent reproducibility bug that never triggers an error.

**Bug 3, scale leakage across splits.** Computing column mean and standard deviation over all rows means a single extreme query row of magnitude `M` inflates `σ_all ≈ M / √R`, squashing every clean training row toward zero. Fit preprocessing statistics on training rows only, always.
""")
