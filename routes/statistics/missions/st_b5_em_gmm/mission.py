META = dict(
    act=2, n=5, year=1977, title="Hidden clusters via EM", tag="Expectation-Maximization & BIC",
    minutes=25, concepts=["em_gmm"], models="",
    brief="""
K-means assumes every cluster is a sphere of equal size. Give it parallel, slanted elliptical clusters and Euclidean distance slices straight across the true groups.

A **Gaussian Mixture Model (GMM)** assigns each cluster its own mean `mu_k`, weight `pi_k`, and full covariance matrix `Sigma_k`. Because cluster labels are hidden, direct MLE has no closed form—so **Expectation-Maximization (EM)** alternates two exact steps:

1. **E-step**: compute soft posterior responsibilities `gamma[i, k] = P(z_i = k | x_i)` using `logsumexp` for numerical stability, plus the exact total log-likelihood.
2. **M-step**: update `weights`, `means`, and regularized full `covs` as `gamma`-weighted sufficient statistics.

Finally, implement **BIC** (`-2 * log_lik + num_params * log(n)`) so you can select the number of clusters `K` without overfitting.
""",
    refs=[],
    reads=[
        dict(t="Dempster, Laird & Rubin (1977) Maximum Likelihood from Incomplete Data via the EM Algorithm", u="https://www.jstor.org/stable/2984875"),
        dict(t="Bishop — Pattern Recognition and Machine Learning, Ch. 9 (Mixture Models & EM)", u="https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf"),
        dict(t="Wasserman — All of Statistics (Mixture Models & Model Selection)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
    ],
    hints=[
        "`e_step`: for each component `k`, `log N(x | mu_k, cov_k) = -0.5 * (d*log(2*pi) + logdet(cov_k) + sum((x - mu_k) * solve(cov_k, (x - mu_k).T).T, axis=1))`. Add `log(weights[k])`, normalize rows with `logsumexp(log_prob, axis=1, keepdims=True)`, and return `(exp(log_prob - log_norm), sum(log_norm))`.",
        "`m_step`: `nk = sum(gamma, axis=0)`, `weights = nk / n`, `means = (gamma.T @ X) / nk[:, None]`, and `covs[k] = (diff.T * gamma[:, k]) @ diff / nk[k] + reg * eye(d)`.",
        "`gmm_bic`: a full-covariance K-component d-dimensional GMM has `(K - 1)` free weights, `K * d` mean entries, and `K * d * (d + 1) // 2` unique covariance entries. Return `-2 * log_lik + num_params * log(n)`.",
    ],
    predict=[
        dict(id="bic_k", q="We fit full-covariance GMMs for `K = 1..6` on `K_true = 3` parallel slanted 2-D ellipses. Which `K` minimizes **BIC**?", lo=1, hi=6, step=1, start=4, tol=1.5, unit="clusters"),
        dict(id="gmm_acc", q="What cluster recovery **accuracy** does full-covariance EM GMM achieve on those 3 slanted overlapping ellipses (where isotropic k-means struggles around ~40%)?", lo=40, hi=100, step=1, start=80, tol=12, unit="%"),
    ],
    knobs=[dict(id="K_true", label="True number of clusters K", options=[2, 3, 4], default=3)],
    goal="BIC recovers K_true, EM log-likelihood climbs monotonically, and full-covariance GMM beats isotropic k-means by at least 15 percentage points.",
    debrief="""
**Why EM climbs monotonically.** At every iteration, the E-step constructs a tight lower bound (the expected complete-data log-likelihood, or ELBO) touching the true marginal log-likelihood at the current parameters. The M-step maximizes that bound in closed form, guaranteeing `log_lik(t+1) >= log_lik(t)` (up to tiny covariance regularization).

**Full covariance vs isotropic k-means.** On parallel slanted ellipses whose length exceeds the gap between neighbors, Euclidean nearest-centroid (k-means) cuts every ellipse crosswise—getting barely ~`55–65%` accuracy. By learning the tilted off-diagonal entries of `Sigma_k`, EM aligns each Gaussian along the cluster ridge and recovers `>95%` accuracy.

**Why BIC beats raw log-likelihood for picking `K`.** Adding extra Gaussians can *always* raise the training log-likelihood by carving up noise. BIC charges `log(n)` nats per extra free parameter (in 2-D, each added component costs 6 parameters: 1 weight + 2 mean coords + 3 covariance entries). Past `K_true`, the complexity penalty outweighs the tiny likelihood gain, producing a crisp V-shaped minimum right at `K_true`.

**On real data.** On 210 real wheat kernels described by area and groove length, BIC picks **K = 3**, the true number of varieties, without seeing a label. The three components match the varieties for **93%** of kernels. The margin over K = 2 is not huge (805 against 819), so treat BIC as evidence and not as proof.
""",
)
