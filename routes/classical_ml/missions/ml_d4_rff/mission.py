META = dict(
    act=4, n=4, year=2007, title="Approximate any kernel in O(nD): Random Fourier Features", tag="Bochner's theorem & fast RBF machines",
    minutes=15, concepts=["rff"], models="",
    brief="""
Exact kernel machines form an $n \\times n$ Gram matrix and factor it in $O(n^3)$ time — great at $n = 300$, impossible at $n = 100{,}000$. Rahimi & Recht (2007) flipped the kernel trick upside down using **Bochner's theorem**: sample $D$ random cosines $z(x) = \\sqrt{2/D}\\cos(W^\\top x + b)$ with $W \\sim \\mathcal{N}(0, 2\\gamma I)$ and $b \\sim \\text{Uniform}(0, 2\\pi)$ so that $\\mathbb{E}[z(x)^\\top z(y)] = \\exp(-\\gamma\\|x - y\\|^2)$!

Implement Random Fourier Features in pure NumPy:

1. `sample_rff_params(d, D, gamma, seed=0)` — sample Gaussian frequencies `W` of shape `(d, D)` with variance `2 * gamma` and phase shifts `b ~ Uniform(0, 2*pi)` of shape `(D,)`.
2. `rff_transform(X, W, b)` — explicit randomized feature map $Z = \\sqrt{2 / D} \\cos(X W + b)$ of shape `(n, D)`.
3. `rff_ridge_fit_predict(X_tr, y_tr, X_te, D=200, gamma=1.0, lam=1e-2, seed=0)` — solve primal linear ridge in **$D \\times D$** space: $(Z_{\\text{tr}}^\\top Z_{\\text{tr}} + \\lambda I_D) w = Z_{\\text{tr}}^\\top y_{\\text{tr}}$, returning $Z_{\\text{te}} w$.
""",
    refs=[],
    reads=[
        dict(t="Rahimi & Recht (2007) — Random Features for Large-Scale Kernel Machines (NeurIPS Test-of-Time)", u="https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html"),
        dict(t="Gregory Gundersen — Random Fourier Features", u="https://gregorygundersen.com/blog/2019/12/23/random-fourier-features/"),
        dict(t="Kevin Murphy — Probabilistic Machine Learning: Advanced Topics (Ch. 17)", u="https://probml.github.io/pml-book/book2.html"),
    ],
    hints=[
        "`sample_rff_params`: use `rng = np.random.default_rng(seed)`, `W = rng.normal(0.0, math.sqrt(2.0 * gamma), size=(d, D))`, and `b = rng.uniform(0.0, 2.0 * math.pi, size=(D,))`.",
        "`rff_transform`: `D = W.shape[1]` and return `math.sqrt(2.0 / D) * np.cos(X @ W + b)`.",
        "`rff_ridge_fit_predict`: transform `X_tr` and `X_te`, form the `D x D` matrix `A = Z_tr.T @ Z_tr + lam * np.eye(D)`, solve `w = np.linalg.solve(A, Z_tr.T @ y_tr)`, and return `Z_te @ w`.",
    ],
    predict=[
        dict(id="err_ratio", q="Increase the number of Random Fourier Features `D` by **16x** (from `D = 32` to `D = 512`). By roughly what factor does the kernel approximation RMSE drop?", lo=1.0, hi=16.0, step=0.5, start=8.0, tol=1.5, unit="x"),
        dict(id="rff_acc", q="On noisy two moons (`n = 600`), exact RBF Kernel Ridge scores ~97%. What test accuracy does RFF Ridge reach using just `D = 128` cosine features?", lo=60.0, hi=100.0, step=1.0, start=80.0, tol=8.0, unit="%"),
    ],
    knobs=[dict(id="D", label="Random features D", options=[16, 128, 512], default=128)],
    goal="Kernel max approximation error drops by > 4x from D=16 to D=1024 (O(1/sqrt(D))), and RFF Ridge at D=256 matches exact RBF Kernel Ridge within 3 pp.",
    debrief="""
Bochner's theorem guarantees that any continuous shift-invariant positive-definite kernel is the Fourier transform of a probability measure. For the Gaussian RBF kernel $\\exp(-\\gamma\\|x - y\\|^2)$, that spectral density is simply $\\mathcal{N}(0, 2\\gamma I)$. Averaging $D$ Monte Carlo cosines $z(x)^\\top z(y)$ shrinks the approximation error at the universal Monte Carlo rate **$O(1/\\sqrt{D})$** — so **16x** more features cuts the RMSE by about **4x** (averaged over 30 random draws, the measured drop is ~3.8x)!

In practice you rarely need machine-precision kernel approximation to match downstream accuracy: on `make_two_moons`, **`D = 128–256`** random cosines already match exact RBF Kernel Ridge within **~1 percentage point**, while shrinking the matrix solve from $O(n^3)$ down to $O(nD^2 + D^3)$ — already ~10x faster at `n = 1200`, with a gap that widens as $n$ grows.

**On real data.** On real 64-dimensional digits the approximation needs more features: `D = 32` gets **89%**, `D = 512` gets **97.5%**, and the exact kernel gets **99%**. Two moons made it look easy.""",
)
