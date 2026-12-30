META = dict(
    act=5, n=5, year=1999, title="Latent factors: NMF & Collaborative Filtering", tag="Multiplicative NMF & biased matrix factorization",
    minutes=20, concepts=["mf_nmf"], models="Used in: recommender systems, topic models, audio separation",
    brief="""
Many tables are close to a product of two thin matrices, `V ≈ W H`. Two classic uses put different demands on the factors.

**Parts of images (NMF).** Pixels hold ink, never negative ink. Requiring `W ≥ 0` and `H ≥ 0` means images can only be built by *adding* parts. Lee and Seung's updates multiply each entry by a non-negative ratio, so signs never flip and the error never rises:

`H ← H · (WᵀV) / (WᵀWH)`, then `W ← W · (VHᵀ) / (WHHᵀ)`

**Recommendations (matrix factorization).** Most ratings are missing, so fit only the observed ones:

`rating ≈ μ + user bias + item bias + P_user · Q_item`

Biases capture generous diners and good restaurants. The dot product is meant to capture *taste*. With items fixed, each user is a small ridge regression, so you alternate between the two sides (**ALS**).

The data is real: digit images for NMF, and 1,161 ratings by 138 diners of 130 Mexican restaurants. A third chart uses simulated ratings with a known rank of 4, so you can check whether the method finds it.
""",
    refs=[],
    reads=[
        dict(t="Lee & Seung (1999), Learning the parts of objects by non-negative matrix factorization", u="https://www.nature.com/articles/44565"),
        dict(t="Koren, Bell & Volinsky (2009), Matrix Factorization Techniques for Recommender Systems", u="https://ieeexplore.ieee.org/document/5197422"),
        dict(t="Google ML: Recommendation Systems", u="https://developers.google.com/machine-learning/recommendation"),
    ],
    hints=[
        "In `nmf_fit`, use the freshly updated `H` when updating `W`, and add `eps` to the denominators. Element-wise `*` and `/`, matrix products with `@`.",
        "In `biased_mf_als`, give each user a design matrix whose first column is ones (its coefficient is the bias) and whose other columns are the item factors for the items they rated.",
        "The target for a user's ridge solve is `r - mu - b_i[items]`. Solve `(AᵀA + reg·I) x = Aᵀ target`, then `x[0]` is the bias and `x[1:]` the factors. Swap the roles for items.",
    ],
    predict=[
        dict(id="bias_gain", q="On real restaurant ratings, how much lower is held-out RMSE with **user and item biases** than when always predicting the average rating?", lo=0, hi=60, step=1, start=40, tol=12, unit="%"),
        dict(id="factor_gain", q="How much lower does RMSE get when you add **4 latent taste factors** on top of the biases? (Negative means worse. The typical diner has rated about 8 restaurants.)", lo=-10, hi=30, step=0.5, start=15, tol=8, unit="%"),
    ],
    knobs=[dict(id="rank", label="Latent factors", options=[2, 4, 10], default=4)],
    goal="Show biases beating the global mean on real ratings, the planted rank 4 (±1) winning on simulated ratings, and NMF parts with more than twice as many near-zero entries as SVD components.",
    debrief="""
**On real restaurant ratings, latent factors add nothing.** Biases cut held-out RMSE by **16%** (0.774 to 0.646). Adding 4 factors changes it by **−0.3%**, very slightly worse, and 2 or 10 factors do no better. The method is not broken: 1,161 ratings spread over 138 people is about 8 each, and that is too few to estimate a personal bias *and* a taste vector. The factors still fit the training ratings more closely, but what they pick up is noise that does not carry over.

**With enough data, the same code finds the structure.** On simulated ratings with a true rank of 4 and 40% of entries observed, biases alone give RMSE **1.31**, rank 4 gives **0.50** (the noise floor is 0.40), and rank 10 climbs back to **0.71**. Meanwhile the error on ratings it was fitted on keeps falling at every rank. Only held-out ratings reveal the right one.

**The lesson for your own recommender:** build the bias-only baseline first. It is a few lines of code, it is hard to beat on small data, and a factor model that does not beat it is not learning taste.

**NMF trades accuracy for readable parts.** With 10 parts, NMF rebuilds digits with **33%** relative error, against **28%** for SVD, which is provably the best rank-10 approximation. In return, **67%** of NMF part entries are near zero, against **34%** for SVD, and every part is a patch of ink you can look at. SVD components need negative ink that cancels out.

NMF depends on its random start, so different seeds can give different parts. Rerun it before you give a part a name.
""",
)
