META = dict(
    act=2, n=3, year=1962, title="Histograms lie with bin edges", tag="Kernel density & CV bandwidth",
    minutes=20, concepts=["kde"], models="",
    brief="""
Move a histogram's bin edges by half a bin width and a bimodal distribution can suddenly look unimodal. **Kernel Density Estimation (KDE)** drops a smooth bump of bandwidth `h` on every observation and averages them—eliminating arbitrary bin origins.

The catch is choosing the **bandwidth `h`**. **Silverman's rule of thumb** assumes a roughly unimodal bell curve and severely over-smooths sharp multi-modal data. **Leave-One-Out Cross-Validation (LOO-CV)** picks `h` by maximizing the held-out log-likelihood `mean_i log p_{-i}(x_i)`—taking care never to let point `i` score itself!
""",
    refs=[],
    reads=[
        dict(t="Jake VanderPlas — In-Depth: Kernel Density Estimation", u="https://jakevdp.github.io/PythonDataScienceHandbook/05.13-kernel-density-estimation.html"),
        dict(t="Wasserman — All of Statistics, Ch. 20 (Nonparametric Curve Estimation)", u="https://www.stat.cmu.edu/~larry/all-of-statistics/"),
        dict(t="Parzen (1962) On Estimation of a Probability Density Function and Mode", u="https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-33/issue-3/On-Estimation-of-a-Probability-Density-Function-and-Mode/10.1214/aoms/1177704472.full"),
        dict(t="Rosenblatt (1956) Remarks on Some Nonparametric Estimates of a Density Function", u="https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-27/issue-3/Remarks-on-Some-Nonparametric-Estimates-of-a-Density-Function/10.1214/aoms/1177728190.full"),
    ],
    hints=[
        "`kde_eval`: form the standardized difference matrix `u = (grid[:, None] - samples[None, :]) / h`. Gaussian: `exp(-0.5*u^2)/sqrt(2*pi)`; Epanechnikov: `0.75*(1 - u^2)` for `|u| <= 1`; Uniform: `0.5` for `|u| <= 1`. Average across samples and divide by `h`.",
        "`silverman_bandwidth`: compute `std = np.std(x, ddof=1)` and `iqr = q75 - q25`, take `scale = min(std, iqr / 1.34)` (falling back to `std` if `iqr == 0`), and return `0.9 * scale * len(x)**(-0.2)`.",
        "`cv_bandwidth`: build the `(n, n)` kernel matrix `K((x_i - x_j) / h)`, set its diagonal to `0.0` so point `i` is excluded, compute `p_loo = K.sum(axis=1) / ((n - 1) * h)`, and maximize `mean(log(maximum(p_loo, 1e-300)))`.",
    ],
    predict=[
        dict(id="silv_bw", q="On our bimodal mixture `0.5 N(-2.5, 0.35^2) + 0.5 N(2.5, 0.35^2)` (n=300), what bandwidth `h` does **Silverman's rule** choose?", lo=0.1, hi=1.5, step=0.02, start=0.4, tol=0.2, unit=""),
        dict(id="cv_bw", q="And what bandwidth `h` does **Leave-One-Out CV** pick (Gaussian kernel) to track the two narrow peaks?", lo=0.05, hi=1.0, step=0.02, start=0.35, tol=0.15, unit=""),
    ],
    knobs=[dict(id="kernel", label="Kernel function", options=["gaussian", "epanechnikov", "uniform"], default="gaussian")],
    goal="LOO-CV selects a tighter bandwidth than Silverman's rule and reduces Integrated Squared Error (ISE) by at least 40%.",
    debrief="""
**Bandwidth dominates kernel choice.** Switch the knob between `gaussian`, `epanechnikov`, and `uniform`: once `h` is tuned by cross-validation, all three kernels recover the two narrow modes with low Integrated Squared Error (ISE).

**Why Silverman's rule fails on bimodal data.** Silverman's formula `0.9 * min(std, IQR / 1.34) * n^(-1/5)` was derived assuming a single Gaussian peak. Here the two separated modes inflate the global standard deviation to `~2.5` (more than `7x` wider than each component's `sigma = 0.35`), so Silverman chooses `h ~ 0.72` and smears both peaks flat!

**Why self-exclusion in LOO-CV is non-negotiable.** If you leave the diagonal `K(0)` in the density estimate, `p(x_i)` contains a `K(0) / (n h)` spike that shoots to `+inf` as `h -> 0`, tricks naive log-likelihood into collapsing `h -> 0`, and memorizes every single data point. Zeroing the diagonal fixes the objective completely.

**On real data.** Total sulfur dioxide in 600 real wines has **two** peaks, because red wines average 46 mg/L and white wines 138. Silverman's rule (`h = 14.3`) and cross-validation (`h = 9.6`) both find them. A bandwidth of 50 merges them into one hump, hiding the most important fact about the data. The dips and bumps describe a mixture, which no single mean could.
""",
)
