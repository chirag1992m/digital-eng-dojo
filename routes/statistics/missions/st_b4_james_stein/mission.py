META = dict(
    act=2, n=4, year=1961, title="Shrink together to beat the mean", tag="James-Stein & Empirical Bayes",
    minutes=20, concepts=["james_stein"], models="",
    brief="""
Estimate three or more independent normal means at once, and the sample mean is **inadmissible**: pulling every estimate partly toward a common center strictly lowers total squared error, no matter what the true means are.

That shock—**Stein's paradox**—is the bridge to **Empirical Bayes**. You will implement positive-part **James-Stein** shrinkage toward zero (`k >= 3`), shrinkage toward the **grand mean** (`k >= 4`), and a **Beta-Binomial Empirical Bayes** estimator that borrows strength across groups by estimating the prior's `alpha` and `beta` from the data's overdispersion above binomial noise.
""",
    refs=[],
    reads=[
        dict(t="Efron & Morris (1977) Stein's Paradox in Statistics", u="https://www.jstor.org/stable/24954030"),
        dict(t="Efron & Hastie — Computer Age Statistical Inference, Ch. 7 (James-Stein & Empirical Bayes)", u="https://hastie.su.domains/CASI/"),
        dict(t="David Robinson — Understanding Empirical Bayes Estimation (Baseball)", u="http://varianceexplained.org/r/empirical_bayes_baseball/"),
    ],
    hints=[
        "`james_stein(y, sigma2)`: for `k <= 2` return `y.copy()`. Otherwise compute `shrink = max(0.0, 1.0 - (k - 2) * sigma2 / sum(y**2))` and return `shrink * y`.",
        "`james_stein_grand_mean(y, sigma2)`: for `k <= 3` return `y.copy()`. Subtract `y_bar = mean(y)`, use `k - 3` in the numerator and `sum((y - y_bar)**2)` in the denominator, and return `y_bar + shrink * (y - y_bar)`.",
        "`empirical_bayes_binomial(hits, trials)`: estimate `mu = sum(hits)/sum(trials)`, observed variance `s2 = var(hits/trials, ddof=1)`, and average binomial noise `v_bin = mu*(1-mu)*mean(1/trials)`. Then `v_prior = (s2 - v_bin) / (1 - mean(1/trials))`, `M = mu*(1-mu)/v_prior - 1`, `alpha = mu*M`, `beta = (1-mu)*M`.",
    ],
    predict=[
        dict(id="mlb_reduction", q="On Efron & Morris's classic 18 MLB players (first 45 at-bats predicting the rest of the season), by what **percentage** does James-Stein grand-mean shrinkage cut prediction MSE vs raw batting averages?", lo=0, hi=95, step=2, start=30, tol=18, unit="%"),
        dict(id="mc_k10_reduction", q="In the Monte Carlo simulation at dimension `k = 10` (`signal_sd = 1.0`, `noise_sd = 1.0`), by what percentage does James-Stein reduce MSE compared to raw MLE?", lo=0, hi=90, step=2, start=25, tol=14, unit="%"),
    ],
    knobs=[dict(id="signal_sd", label="True signal spread τ (MC sweep)", options=[0.5, 1.0, 2.5], default=1.0)],
    goal="James-Stein cuts MLB rest-of-season MSE by at least 50% and beats raw MLE for every dimension k >= 3.",
    debrief="""
**Why shrinkage beats the unbiased MLE in `k >= 3` dimensions.** Every noisy measurement `y_i = theta_i + eps_i` adds independent noise variance `sigma^2`, so `E[||y||^2] = ||theta||^2 + k * sigma^2`. High-dimensional vectors of noisy estimates systematically **overshoot** the origin (and their own grand mean). Pulling them back by the James-Stein factor removes more noise variance than the small bias it introduces—trading individual unbiasedness for dramatically lower total risk.

**Efron & Morris's 18 baseball players.** After 45 at-bats, Roberto Clemente hit `.400` and Thurman Munson hit `.178`, yet binomial sampling noise alone has standard deviation `~0.066`—larger than the true talent spread across MLB starters! Shrinking toward the `.265` grand mean (or fitting a Beta-Binomial Empirical Bayes prior) slashes rest-of-season MSE by **~70%**, more than 3× better than trusting each player's raw early average.

Try the **signal spread knob (`tau`)**: when true group differences are small (`tau = 0.5`), shrinkage cuts MSE dramatically; when true differences are huge (`tau = 2.5`), James-Stein automatically shrinks much less (`(k-2)*sigma2 / ||y||^2` gets small) and still beats MLE!
""",
)
