CAUSE = "The model embedded the unmasked test labels during forward"
META = dict(
    act=6, n=7, kind="incident", run_any=True, year=2024, title="Ninety-nine percent on Friday", tag="Debug a tabular model",
    minutes=15, concepts=[], models="TabPFN, TabICL, and any batch-evaluated tabular pipeline",
    brief="""
**From the ML platform channel, Monday 09:05.**

> On Friday the new tabular in-context model hit 99% accuracy in our offline evaluation notebook. We deployed it over the weekend. In production—where customer labels are actually unknown—it is scoring right around 50% (coin flip). Even worse, replaying the same customer alone versus inside a batch changes its predicted probabilities.

Run the experiment first and compare the **offline notebook** curve against **production** serving. Then commit to a diagnosis, fix the file, and pass all four tests.

There are **three** silent leakage bugs in this file. One explains the 99% → 50% cliff. The other two hide inside batch evaluation and only show up when serving single queries or outlier rows.
""",
    refs=[],
    reads=[dict(t="TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second", u="https://arxiv.org/abs/2207.01848")],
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
**Bug 1, the one-letter label leak.** `forward` carefully builds `known` with `known[:, n_train:] = self.classes`—and then passes `y` instead of `known` into `self.label(...)`. During training and offline validation, `y` holds the true labels, so the model learns to ignore the features entirely and copy the label embedding for ~99.5% accuracy. In production, real labels do not exist (they are replaced with the unknown token), so the model guesses blindly at ~50%.

A five-line unit test (`test_no_label_leak`) makes this impossible: overwrite `y[:, n_train:]` with random values and assert that the output logits change by **0.0**.

**Bug 2, test-to-test attention.** Returning an all-True mask lets test rows read each other. Predictions now depend on batch size and on which other queries happen to share a batch—a silent reproducibility bug that never triggers an error.

**Bug 3, scale leakage across splits.** Computing column mean and standard deviation over all rows means a single extreme query row shifts the normalized coordinates of every training row and every other query in the batch. Fit preprocessing statistics on training rows only, always.
""")
