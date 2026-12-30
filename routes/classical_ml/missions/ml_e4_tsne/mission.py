META = dict(
    act=5, n=4, year=2008, title="Preserve neighborhoods: MDS & t-SNE", tag="Perplexity search, Cauchy tails & crowding",
    minutes=22, concepts=["tsne"], models="Used in: embedding maps, single-cell biology plots",
    brief="""
You have 150 images of handwritten digits, each a point in 64 dimensions, and you want a flat map of them. Something has to give, and the two methods here give up different things.

**Classical MDS** tries to keep *all distances*. It turns squared distances into a Gram matrix by double centering, `−½ H D² H`, and takes the top two eigenvectors. Large distances dominate, so close neighbours can end up jumbled.

**t-SNE** tries to keep *neighbourhoods*. It works in three stages:

1. Around each image, fit a Gaussian just wide enough to cover about `perplexity` neighbours. The width comes from a binary search on entropy. This gives the affinities `P`.
2. In the map, measure affinity with a heavy-tailed curve, `1 / (1 + distance²)`, normalized to `Q`. The heavy tail lets moderately distant points spread out, which relieves crowding.
3. Move the map points downhill on `KL(P‖Q)`.

The experiment scores both maps on real digits. It also checks a common misuse: reading meaning into the gaps between t-SNE clusters.
""",
    refs=[],
    reads=[
        dict(t="van der Maaten & Hinton (2008), Visualizing Data using t-SNE", u="https://www.jmlr.org/papers/v9/vandermaaten08a.html"),
        dict(t="Wattenberg, Viégas & Johnson (Distill, 2016), How to Use t-SNE Effectively", u="https://distill.pub/2016/misread-tsne/"),
        dict(t="Murphy, Probabilistic Machine Learning: An Introduction, Ch. 20", u="https://probml.github.io/pml-book/book1.html"),
    ],
    hints=[
        "For MDS, `H = np.eye(n) - 1/n`. `np.linalg.eigh` sorts eigenvalues ascending, so take the last ones, clip negatives to 0, and scale each eigenvector by the square root of its eigenvalue.",
        "In the perplexity search, higher `beta` means a narrower Gaussian and **lower** entropy. If entropy is above `log2(perplexity)`, raise `beta` (double it until you have an upper bound, then bisect). Subtract the row's smallest distance first to avoid underflow.",
        "With `num = 1 / (1 + D)` (zero diagonal) and `F = (P - Q) * num`, the gradient for all points at once is `4 * (F.sum(axis=1)[:, None] * Y - F @ Y)`.",
    ],
    predict=[
        dict(id="mds_keep", q="Take each digit image's 10 nearest neighbours in 64 dimensions. After **classical MDS** flattens everything to 2D, what share of them are still among its 10 nearest?", lo=0, hi=100, step=1, start=20, tol=20, unit="%"),
        dict(id="tsne_keep", q="And after **t-SNE** at perplexity 15?", lo=0, hi=100, step=1, start=40, tol=20, unit="%"),
    ],
    knobs=[dict(id="perplexity", label="Perplexity", options=[5, 15, 40], default=15)],
    goal="Show t-SNE keeping at least 1.3× as many 10-nearest neighbours as classical MDS on real digits, with more map neighbours sharing the same digit.",
    debrief="""
**t-SNE keeps neighbourhoods.** It preserves **75%** of each image's 10 nearest neighbours, against **50%** for MDS and 7% for a random layout. The nearest point on the map shows the same digit **97%** of the time, against **88%** for MDS. No labels were used to draw either map.

**MDS keeps the big picture.** Compare the distances between the five digit groups in the original 64 dimensions with those on the map: MDS correlates at **0.98**.

**So can you trust the gaps in a t-SNE plot?** It depends on a setting you picked. That same correlation is **0.20** at perplexity 5, **0.86** at 15, and **0.96** at 40. All three maps look equally convincing, and their neighbourhood scores are close (71 to 77%). Even at perplexity 15, rerunning with three random seeds changes the relative distance between one pair of groups by a factor of **1.5**.

**How to read a t-SNE map:**

- Points close together: probably similar.
- Distance between clusters: do not interpret it without checking other perplexities and seeds.
- Cluster size: not meaningful, because every point's Gaussian is scaled to cover the same number of neighbours.
- For downstream models, use PCA or the original features. This t-SNE has no way to place a new point.

This is an exact `O(n²)` version on 150 images. Production libraries use approximations to handle many thousands.
""",
)
