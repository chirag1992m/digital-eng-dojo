META = dict(
    act=1, n=4, year=1936, title="LDA, QDA, and Naive Bayes", tag="Generative vs discriminative classifiers",
    minutes=15, concepts=["generative"], models="",
    brief="""
Discriminative models like logistic regression learn $P(y \\mid x)$ directly. **Generative** classifiers instead model each class density $P(x \\mid y = k)$ and prior $P(y = k)$, then invert via Bayes' rule.

When the class-density assumption holds, generative models reach high accuracy with **tiny sample sizes** (Ng & Jordan 2001). When the density assumption breaks — heavy tails, bimodality, or ignored feature correlations — discriminative models win asymptotically.

Implement the three classical Gaussian generative classifiers in pure NumPy:

1. `GaussianNB(var_smoothing=1e-9)` — independent per-feature Gaussians per class, computing normalized log-posteriors via `logsumexp` (zero underflow even in high dimensions).
2. `LDA(reg=1e-4)` — shared pooled regularized covariance across classes, reducing Bayes' rule to **linear** discriminant scores $x^T \\Sigma^{-1}\\mu_k - \\frac{1}{2}\\mu_k^T \\Sigma^{-1}\\mu_k + \\log \\pi_k$.
3. `QDA(reg=1e-4)` — per-class regularized covariances $\\Sigma_k$, unlocking **quadratic** curved decision boundaries (ellipses, hyperbolas, parabolas).
""",
    refs=[],
    reads=[
        dict(t="Ng & Jordan (2001) — On Discriminative vs. Generative Classifiers (NeurIPS)", u="https://proceedings.neurips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html"),
        dict(t="Fisher (1936) — The Use of Multiple Measurements in Taxonomic Problems", u="https://onlinelibrary.wiley.com/doi/10.1111/j.1469-1809.1936.tb02137.x"),
        dict(t="Hastie, Tibshirani & Friedman — The Elements of Statistical Learning, Ch. 4.3–4.4", u="https://hastie.su.domains/ElemStatLearn/"),
    ],
    hints=[
        "`GaussianNB`: store `classes_`, `log_priors_`, `means_`, `vars_ = np.var(Xk, axis=0) + self.var_smoothing`. In `predict_log_proba`, sum `-0.5 * (log(2*pi*var) + (x - mean)^2 / var)` over features, add `log_priors_`, and subtract `logsumexp(log_joint, axis=1, keepdims=True)`.",
        "`LDA`: compute pooled covariance `S_w / max(n - K, 1) + reg * np.eye(d)`, solve `W = np.linalg.solve(cov, means.T).T`, set `b = -0.5 * np.sum(means * W, axis=1) + log_priors`, and normalize `X @ W.T + b` via `logsumexp`.",
        "`QDA`: for each class `k`, compute `cov_k = (Xc.T @ Xc) / max(n_k - 1, 1) + reg * np.eye(d)`, Cholesky factor `L = np.linalg.cholesky(cov_k)`, `logdet = 2 * sum(log(diag(L)))`, and quadratic form `sum(solve(L, (X - mu_k).T) ** 2, axis=0)`. Score is `log_prior - 0.5 * logdet - 0.5 * quad`, normalized with `logsumexp`.",
    ],
    predict=[
        dict(
            id="qda_acc",
            q="On the **crossed ellipses** dataset (two classes with identical mean `[0, 0]` and opposite `±0.95` covariance), LDA, Naive Bayes, and linear logistic regression all score ~50% chance. What test accuracy does **QDA** reach?",
            lo=40.0, hi=100.0, step=1.0, start=65.0, tol=8.0, unit="%",
        ),
        dict(
            id="lda_skew_acc",
            q="On the **skewed bimodal non-Gaussian** dataset at large sample size `n = 400`, Logistic Regression reaches ~92% accuracy. What accuracy does **LDA** get when its single-Gaussian assumption fails?",
            lo=40.0, hi=100.0, step=1.0, start=88.0, tol=10.0, unit="%",
        ),
    ],
    knobs=[dict(id="scenario", label="Data geometry scenario", options=["equal_cov", "crossed_cov", "correlated_nb"], default="crossed_cov")],
    goal="At n = 30 on 14D Gaussian data, LDA beats Logistic Regression; on skewed non-Gaussian data at n = 400, Logistic beats LDA by > 15 pp; and on crossed ellipses, QDA beats LDA by > 30 pp.",
    debrief="""
This experiment captures **Ng & Jordan's (2001)** classic trade-off between generative and discriminative classifiers — plus the structural differences across **GaussianNB**, **LDA**, and **QDA**:

- **Tiny data, well-specified Gaussians (`n = 30, d = 14`).** Generative **LDA** and **GaussianNB** estimate class means (plus a shrunken covariance), reaching **~82%** (LDA) and **~80%** (NB), while converged **Logistic Regression** overfits the 14D margin at **~80%**. At `n = 50` the LDA lead grows to ~5 pp, and by `n = 400` all three meet near 86%. The gap is real but modest: Ng & Jordan's point is about how *fast* each model reaches its ceiling.
- **Large data, broken Gaussian assumptions (`n = 400`, skewed bimodal class).** A far-right sub-cluster pulls class 1's sample mean far to the right, dragging **LDA's** threshold right through the middle of the main class-1 cluster (**~76% accuracy**). Discriminative **Logistic Regression** ignores distant well-classified points and places the boundary right in the valley (**~92%**).
- **Unequal covariances (`crossed_cov`).** Two X-shaped classes sharing mean `[0, 0]` and marginal variances blind every linear and diagonal model (~50% chance). **QDA's** per-class covariances carve out the exact hyperbolic boundary and leap to **~86%**.
- **Correlated noise (`correlated_nb`).** Try switching the knob to `correlated_nb`: **GaussianNB** ignores the `0.925` feature correlation (~71%), while **LDA** uses feature 2 to cancel noise in feature 1 (~93%).

**On real data.** On breast cancer diagnosis with 20 training tumours, Naive Bayes scores **~88%** while LDA and QDA sit near **78%**: they cannot estimate a 30×30 covariance from 20 rows. With 400 rows the order flips, and LDA and QDA (**~96%**) pass Naive Bayes (**~94%**), whose independence assumption is wrong for these correlated measurements.""",
)
