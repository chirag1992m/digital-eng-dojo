META = dict(
    act=3, n=5, year=2013, title="Borrow yesterday to shrink variance",
    tag="CUPED covariate adjustment",
    minutes=15, concepts=["cuped"],
    models="Microsoft ExP, Booking.com, Netflix, Airbnb, DoorDash, and Statsig",
    brief="""
Most of the variance in an online experiment has nothing to do with your feature change: power users were already heavy spenders yesterday, and casual visitors were already light spenders.

**CUPED** (Controlled-experiment Using Pre-Experiment Data, Deng et al. 2013) removes that predictable user-to-user baseline without biasing the treatment effect:

1. Compute a single pooled slope `theta = Cov(Y, X) / Var(X)` across **all** users, ignoring treatment assignment.
2. Adjust every user's outcome via `Y_cuped = Y - theta * (X - mean(X))` using the **pooled** covariate mean.
3. Run your usual two-sample comparison on `Y_cuped`.

Because `X` is measured *before* randomization, `E[X_trt] = E[X_ctrl]`, so subtracting `theta * (X - mean(X))` leaves the expected lift untouched while shrinking outcome variance by a factor of `(1 - rho^2)`.

Implement `cuped_theta`, `cuped_adjust`, and `cuped_ab_test` in NumPy, then sweep pre-post correlation `rho` from `0.0` to `0.9` to verify the `rho^2` variance-reduction law and the `1 / (1 - rho^2)` free-traffic multiplier.
""",
    refs=[],
    reads=[
        dict(t="Deng, Xu, Kohavi & Walker (2013): Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (WSDM)", u="https://dl.acm.org/doi/10.1145/2433396.2433413"),
        dict(t="Kohavi, Tang & Xu: Trustworthy Online Controlled Experiments (Ch. 22: Variance Reduction)", u="https://experimentguide.com/"),
        dict(t="Booking.com AI: How Booking.com increases the power of online experiments with CUPED", u="https://booking.ai/how-booking-com-increases-the-power-of-online-experiments-with-cuped-995d186fff1d"),
    ],
    hints=[
        "`cuped_theta(y, x)` is the ordinary least-squares slope: `sum((y - y.mean()) * (x - x.mean())) / sum((x - x.mean())**2)` (return `0.0` if `x` has zero variance).",
        "`cuped_adjust(y, x, theta=None)` computes `theta = cuped_theta(y, x)` when `theta is None`, then returns `y - theta * (x - np.mean(x))`.",
        "In `cuped_ab_test`, concatenate control and treatment into `y_all` and `x_all`, compute ONE pooled `theta` and ONE pooled `cuped_adjust(y_all, x_all, theta)`, then split back into control and treatment before computing Welch standard errors and p-values.",
    ],
    predict=[
        dict(
            id="var_red",
            q="When pre-experiment covariate `X` and post-experiment outcome `Y` have correlation `rho = 0.75`, what percentage of variance does CUPED remove?",
            lo=0, hi=100, step=1, start=30, tol=12, unit="%",
        ),
        dict(
            id="ess_mult",
            q="At `rho = 0.75`, CUPED gives the same standard error as multiplying your experiment traffic by what factor (`1 / (1 - rho^2)`)?",
            lo=1.0, hi=6.0, step=0.1, start=1.5, tol=0.6, unit="×",
        ),
    ],
    knobs=[
        dict(id="rho", label="Pre-post correlation (rho)", options=[0.3, 0.75, 0.9], default=0.75),
    ],
    goal="Empirical variance reduction matches rho² within 4 percentage points across the sweep, and CUPED achieves higher detection power than the raw t-test.",
    debrief="""
**CUPED is the closest thing to a free lunch in online experimentation.**

Across the correlation sweep, empirical variance reduction sits right on the theoretical parabola **`rho²`**, and the effective sample-size multiplier tracks **`1 / (1 - rho²)`**:

- At `rho = 0.30`: `9%` variance reduction (`1.10×` effective traffic — modest).
- At `rho = 0.75`: **`56.3%` variance reduction (`2.29×` effective traffic)** — cutting experiment duration in half!
- At `rho = 0.90`: **`81.0%` variance reduction (`5.26×` effective traffic)** — equivalent to running five times as many users.

Two rules keep CUPED strictly valid:
1. **`X` must be strictly pre-experiment** (unaffected by treatment). Adjusting on a post-treatment variable introduces post-treatment bias and can erase or invert the true causal effect.
2. **Pool `theta` and `mean(X)` across all users.** Estimating separate slopes per arm without pooling breaks invariance to covariate shifts and creates finite-sample bias—a bug you will hunt down in the next mission!

**On real data.** School grades are an ideal CUPED covariate. Splitting 649 real students at random, adjusting the final grade for the first-period grade removes **75%** of the variance, worth **4×** as many students. The second-period grade removes **84%**, but use it only if it was recorded *before* the experiment began. A covariate that the treatment can affect will remove part of the effect as well.
""",
)
