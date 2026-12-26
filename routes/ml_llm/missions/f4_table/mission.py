META = dict(
    act=6, n=4, year=2022, title="Learn the table while reading it", tag="Tabular in-context learning",
    minutes=20, concepts=[], models="TabPFN, TabICL",
    brief="""
Tables were the domain of gradient-boosted trees, not of neural networks. TabPFN took an idea from language models: do not train on the table at all. Put the labelled rows **into the context** and let a pretrained transformer fill in the missing labels.

It gets this ability from millions of rows of invented tables, each with its own hidden rule. You write the model: scaling, mask and labels. The experiment invents the tables.

Where people slip: leaks. The test labels are in `y`, and the test rows are in the mean of `x`. If either reaches the model, training looks brilliant and the result is worthless.
""",
    refs=[],
    reads=[dict(t="Code: nanoTabPFN, small enough to read", u="https://github.com/automl/nanoTabPFN"),
           dict(t="Code: TabPFN", u="https://github.com/PriorLabs/TabPFN"),
           dict(t="TabPFN: a transformer that solves small tabular problems in a second", u="https://arxiv.org/abs/2207.01848")],
    hints=["Mean and std from `x[:, :n_train]` only, applied to all rows, then `clamp(-5, 5)`.",
           "All rows may read columns `0 … n_train - 1` of the mask. Add the diagonal with `torch.eye(..., dtype=torch.bool)`.",
           "`known = y.clone()`, then set `known[:, n_train:]` to the extra class `self.classes`. Embed `known`, never `y`."],
    predict=[dict(id="gap", q="New tables with 64 labelled rows. The transformer fits nothing. Logistic regression is fitted to each table. How many points is the transformer ahead? (Negative: behind.)", lo=-20, hi=25, step=0.5, start=-5, tol=5, unit="points"),
             dict(id="few", q="Only 8 labelled rows, 6 columns. Accuracy of the transformer on the other rows (guessing: 50%)?", lo=50, hi=100, step=1, start=80, tol=8, unit="%")],
    knobs=[dict(id="dim", label="Model width", options=[64, 128], default=128)],
    goal="At least 3 points better than logistic regression on new tables with 64 labelled rows.",
    debrief="""
The transformer wins by 4 to 6 points without fitting anything. One forward pass takes a few milliseconds. At 8 rows the lead is small, because nobody can see a rule in 8 rows. With more rows it grows: 85% against 78% at 128. Logistic regression can only draw a straight boundary, while the transformer has met curved and stepped ones.

What happened here is **learning to learn**. Across thousands of tables, the only thing that stayed the same was the task: look at labelled rows, guess the rule, apply it. So that is what the weights hold.

Now the fine print. The test tables come from the **same generator** as the training tables, so the transformer knows what kinds of rules to expect. That is a home advantage logistic regression does not have. On real data the question becomes how well invented tables resemble real ones, and most of the work behind TabPFN went into that generator. We did not test boosted trees here either, and they are the opponent to beat in practice.

Shuffling the rows changes no prediction, by construction. Shuffling the **columns** would, because our model has one weight per column. Later versions of TabPFN attend over columns too.
"""
)
