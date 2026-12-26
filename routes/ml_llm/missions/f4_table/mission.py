META = dict(
    act=6, n=4, year=2022, title="Learn the table while reading it", tag="Tabular in-context learning",
    minutes=20, concepts=[], models="TabPFN, TabICL",
    brief="""
Tables were the domain of gradient-boosted trees, not of neural networks. TabPFN (a Prior-Data Fitted Network) took an idea from language models: do not train on the new table at all. Put the labelled rows `D_train` **into the context**, and a single forward pass approximates the Bayesian posterior predictive `p(y_test | x_test, D_train)`.

It learns this ability offline on millions of rows of invented tables, each drawn from a random hidden rule. You write the model: training-only column scaling, block attention mask, and masked row embeddings. The experiment invents the tables.

### Formula

```math
Training-only standardisation (column j, fit on rows 0 .. n_train − 1 only):
  μ_j = mean(x[:, :n_train, j])
  σ_j = std(x[:, :n_train, j], unbiased=True) + 10⁻⁶
  z[:, :, j] = clip( (x[:, :, j] − μ_j) / σ_j,  −5,  +5 )

Row token representation (no positional encodings → row-order invariant):
  known[:, :n_train] = y[:, :n_train]
  known[:, n_train:] = classes          ("unknown" label id)
  h_i = Linear(z_i) + Embed(known_i)

2×2 block attention mask M ∈ {0, 1}^(R × R)   (True = may attend):
  M = [  1_(n_tr × n_tr)    0_(n_tr × n_te)  ]
      [  1_(n_te × n_tr)    I_(n_te × n_te)  ]
  (every row reads all training rows; each test row reads itself, never another test row)

In-context posterior predictive:
  logits_test = Head( Encoder(h, M)[:, n_train:] )   ≈ log p(y_test | x_test, D_train)
```

### Shapes

```math
scale_columns(x, n_train):       x (B, R, F) → (B, R, F)
table_mask(n_train, n_rows):     → (R, R) bool    (True = may attend)
TableModel.forward(x, y, n_tr):  x (B, R, F), y (B, R) → logits (B, R − n_tr, classes)
```

Where people slip: leaks. The test labels sit in `y`, and the test rows sit in `x`. If test labels reach `self.label`, or test rows enter the column mean/std or attend to each other, offline scores look brilliant and production fails.
""",
    refs=[],
    reads=[
          dict(t='TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second (Hollmann et al., 2022)', u='https://arxiv.org/abs/2207.01848', paper=True),
          dict(t='Code: nanoTabPFN, small enough to read', u='https://github.com/automl/nanoTabPFN'),
          dict(t='Code: TabPFN', u='https://github.com/PriorLabs/TabPFN'),
    ],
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
