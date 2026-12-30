META = dict(
    act=3, n=5, year=2016, title="Second-order Newton trees (XGBoost)", tag="Exact G/H split gain, L2 leaves & histogram binning",
    minutes=20, concepts=["xgboost"], models="Used in: XGBoost, LightGBM, CatBoost",
    brief="""
Gradient boosting fits each tree to the slope of the loss. XGBoost also uses the **curvature**, which turns every decision in tree building into one formula.

For each row, take the gradient `g = p − y` and hessian `h = p(1 − p)` of the log-loss. If a leaf holds sums `G` and `H`, the loss is approximately the parabola `G·w + ½(H + λ)w²`, so:

- the best leaf value is **`w* = −G / (H + λ)`**
- the value of a split is **`½ [G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)] − γ`**

`λ` shrinks leaves that rest on little evidence. `γ` is a price per split: if the improvement does not cover it, the split is not made.

The second idea is speed. Instead of sorting every column at every node, put each feature into 32 **bins** once, add up `g` and `h` per bin, and scan the bins.

The data is real: 600 Portuguese white wines to train on, 4,298 to test. The question is whether tasters rated the wine 6 or better, given 11 lab measurements.
""",
    refs=[],
    reads=[
        dict(t="Chen & Guestrin (2016), XGBoost: A Scalable Tree Boosting System", u="https://arxiv.org/abs/1603.02754"),
        dict(t="XGBoost docs: Introduction to Boosted Trees", u="https://xgboost.readthedocs.io/en/stable/tutorials/model.html"),
        dict(t="Ke et al. (2017), LightGBM: A Highly Efficient Gradient Boosting Decision Tree", u="https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html"),
    ],
    hints=[
        "`xgb_split_gain` is three copies of `G² / (H + λ)`: left plus right minus parent, halved, minus `gamma`. Write it with plain operators and it works on whole arrays.",
        "Fill all histograms with one `np.bincount`: shift feature `j`'s bins by `j * B`, flatten, and pass `weights=np.repeat(g, d)`. A cumulative sum along the bins gives `G_L`, and `G_R` is the total minus `G_L`.",
        "In `fit`, start at the log-odds of `y`. Each round: `p = sigmoid(F)`, `g = p - y`, `h = p * (1 - p)`, grow a tree, then `F += lr * tree values`. Children that fail `min_child_weight` get a gain of minus infinity.",
    ],
    predict=[
        dict(id="loss_ratio", q="After 120 rounds, how many times **higher** is test log-loss with almost no leaf shrinkage (`λ = 0.01`) than with strong shrinkage (`λ = 10`)?", lo=0.5, hi=3.0, step=0.05, start=2.2, tol=0.5, unit="x"),
        dict(id="leaf_cut", q="Charging `γ = 2` per split removes what share of all leaves (at `λ = 1`)?", lo=0.0, hi=100.0, step=1.0, start=30.0, tol=25.0, unit="%"),
    ],
    knobs=[dict(id="reg_lambda", label="L2 leaf penalty λ", options=[0.01, 1.0, 10.0], default=1.0)],
    goal="Show final test log-loss falling as λ rises from 0.01 to 1 to 10, and γ = 2 removing more than half of the leaves.",
    debrief="""
**All three models overfit; shrinkage decides how badly.** Test log-loss bottoms out near **0.50** for every `λ`, after roughly 25 to 40 rounds. By round 120, `λ = 0.01` has climbed to **0.67**, *worse* than the 0.64 you get by predicting the base rate, while `λ = 10` is still at **0.52**. The unregularized leaves reach a size of **4.9**: a leaf holding a few wines with `H` near zero can demand an enormous correction, and `λ` in the denominator is what stops it.

**Accuracy hides this.** All three score about **77%**. The damage is in the confidence, which log-loss sees and accuracy does not. If you use the probabilities, watch log-loss.

**γ prunes for free.** At `γ = 2`, **~88%** of the leaves disappear (1,745 down to about 200 for `λ = 1`) and test log-loss *improves* from 0.60 to 0.50. Most of those splits were fitting noise.

**Histograms trade a little precision for speed.** With 32 bins, finding one root split among 50,000 rows runs about **9× faster** than the sorted scan here, and the gap grows with more rows. Binning is done once, before the first tree.
""",
)
