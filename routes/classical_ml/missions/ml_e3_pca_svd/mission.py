META = dict(
    act=5, n=3, year=1936, title="Compress along variance: PCA & Whitening", tag="SVD PCA, Eckart-Young & ZCA whitening",
    minutes=18, concepts=["pca_svd"], models="Used in: compression, visualization, embedding post-processing",
    brief="""
A handwritten digit in this dataset is 64 pixel values, but the pixels are far from independent. Neighbours tend to be inked together, and the corners are almost always blank. **PCA** finds a rotated set of axes, ordered by how much the data varies along them, so you can keep the first few and drop the rest.

You will build:

1. `pca_fit`: center the data and take its SVD, `X − mean = U S Vᵀ`. The rows of `Vᵀ` are the components, and `S² / (n − 1)` are their variances.
2. `pca_transform` and `pca_inverse_transform`: compress each image to `k` numbers and rebuild it.
3. `zca_whiten`: remove all correlation and equalize variance with `V diag(1/√(λ + ε)) Vᵀ`. The final `Vᵀ` rotates back, so output pixel `j` still looks like input pixel `j`.

The **Eckart-Young theorem** says no other `k`-dimensional linear projection rebuilds the data better, and that the error is exactly the sum of the variances you threw away. The experiment checks this on 1,797 real digit images.
""",
    refs=[],
    reads=[
        dict(t="Shlens (2014), A Tutorial on Principal Component Analysis", u="https://arxiv.org/abs/1404.1100"),
        dict(t="Powell & Lehe, Principal Component Analysis Explained Visually", u="https://setosa.io/ev/principal-component-analysis/"),
        dict(t="Hastie, Tibshirani & Friedman, ESL Ch. 14.5: Principal Components", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`np.linalg.svd(X - mean, full_matrices=False)` returns singular values already sorted. Variances are `S**2 / (n - 1)`, and the ratio divides by the sum over **all** components, so compute it before slicing to `n_components`.",
        "An SVD can flip the sign of any component. Find the largest-magnitude entry of each row with `np.argmax(np.abs(Vt), axis=1)` and multiply the row by that entry's sign.",
        "For ZCA, use `np.linalg.eigh` on the covariance, clip tiny negative eigenvalues to 0, and apply `V @ np.diag(1 / np.sqrt(eig + eps)) @ V.T` to the centered data.",
    ],
    predict=[
        dict(id="k90", q="How many principal components (out of 64) do you need to keep **90% of the variance** of real handwritten digits?", lo=1, hi=64, step=1, start=45, tol=12, unit="components"),
        dict(id="acc8", q="Compress each digit from 64 pixels to just **8 numbers**, then classify it by its single nearest neighbour. What accuracy do you get? (All 64 pixels give about 98%.)", lo=10, hi=100, step=1, start=60, tol=15, unit="%"),
    ],
    knobs=[dict(id="n_components", label="Components kept", options=[2, 4, 8], default=8)],
    goal="Match reconstruction error to the discarded eigenvalues, keep 90% of digit variance in under 32 components, and cut neighbouring-pixel correlation by more than half while ZCA outputs stay aligned with their own pixels.",
    debrief="""
**21 of 64 components hold 90% of the variance.** The first alone holds 15%. There is no sharp elbow in the scree curve: real images rarely have one clean "true" dimension, unlike textbook examples.

**You need less variance than you think.** Eight components keep only **68%** of the variance, yet 1-NN accuracy is **96%**, against **98.4%** with all 64 pixels. With 24 components it matches the full image. Two components reach just **57%**, so a 2D scatter plot of digits hides a lot of structure that is really there.

**Eckart-Young is exact.** Measured reconstruction error equals the sum of the discarded eigenvalues to about 15 decimal places at every `k`. That is why the scree curve tells you the reconstruction error before you rebuild anything.

**ZCA against PCA whitening.** Both remove correlation. ZCA rotates back to pixel space, so each output correlates **0.87** with its own input pixel, against **0.07** for PCA whitening, whose outputs are mixtures of all pixels. The average correlation between neighbouring pixels drops from **0.34** to **0.09**. It does not reach zero because `ε = 0.01` deliberately refuses to blow up directions that hold almost no variance, such as the blank corners.

**What PCA does not know.** It ranks directions by variance and never sees the labels. A low-variance direction can still be the one that separates your classes.
""",
)
