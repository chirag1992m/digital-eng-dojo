META = dict(
    act=4, n=5, year=2006, title="Distributions over functions: Gaussian Processes", tag="Cholesky GP posterior & marginal likelihood",
    minutes=20, concepts=["gp"], models="Used in: Bayesian optimization, geostatistics, sensor calibration",
    brief="""
Most regressors return a number. A **Gaussian process** returns a number *and how sure it is*.

The assumption is simple: values at nearby inputs are correlated, and the kernel says how strongly. With an RBF kernel, `k(a, b) = exp(−(a − b)² / 2ℓ²)`, two readings much closer than the **lengthscale** `ℓ` almost agree, and two readings several lengthscales apart tell you nothing about each other. Conditioning on the readings you have gives, at every other input:

- **mean** `k*ᵀ (K + σₙ² I)⁻¹ y`
- **variance** `k** − k*ᵀ (K + σₙ² I)⁻¹ k*`, which grows wherever data is missing

How do you choose `ℓ` without a validation set? Score it by the **log marginal likelihood**, the probability that a GP with this `ℓ` would have produced your data. It rewards fit and charges for flexibility.

The data is ten days of real hourly temperature in Washington DC. You see 60 readings, and we hide a 36-hour stretch in the middle as if the sensor had died. Fill in the rest, and say how far to trust it.
""",
    refs=[],
    reads=[
        dict(t="Görtler, Kehlbeck & Deussen (Distill, 2019), A Visual Exploration of Gaussian Processes", u="https://distill.pub/2019/visual-exploration-gaussian-processes/"),
        dict(t="Rasmussen & Williams (2006), Gaussian Processes for Machine Learning, Ch. 2 and 5", u="https://gaussianprocess.org/gpml/"),
    ],
    hints=[
        "`pairwise_sq_dists(X1, X2)` from `cml_lab.utils` gives all squared distances. Divide by `2 * lengthscale**2`, negate, exponentiate, multiply by `variance`.",
        "Never invert `K`. With `L = np.linalg.cholesky(K + (noise_var + 1e-8) * np.eye(n))`, solve `L a = y` and then `L.T alpha = a`. For the variance, solve `L v = K_s` and subtract the column sums of `v * v`.",
        "The log determinant comes free from the same factor: `0.5 * log det(K) = sum(log(diag(L)))`. The likelihood is `-0.5 * y @ alpha` minus that, minus `0.5 * n * log(2π)`.",
    ],
    predict=[
        dict(id="best_ls", q="Outdoor temperature follows a daily cycle. Which lengthscale, in **hours**, gives the 60 readings the highest marginal likelihood?", lo=1.0, hi=36.0, step=1.0, start=20.0, tol=6.0, unit="h"),
        dict(id="cover_24", q="A `2σ` band promises to contain about 95% of hidden temperatures. With the lengthscale set to **24 hours**, what share does it really contain?", lo=0.0, hi=100.0, step=1.0, start=95.0, tol=25.0, unit="%"),
    ],
    knobs=[dict(id="lengthscale", label="Lengthscale (hours)", options=[1.0, 5.0, 24.0], default=5.0)],
    goal="Show that marginal likelihood picks a lengthscale between 2 and 8 hours whose error is within 25% of the best possible and whose 2σ band covers at least 90%, while a 24-hour lengthscale covers under 70%.",
    debrief="""
**The likelihood found a good lengthscale without a validation set.** It peaks at **4 hours**. That model predicts hidden hours to within **0.99 °C** RMSE, close to the best on the grid (0.95 at 8 hours), and its 2σ band covers **97%** of the hidden temperatures. Predicting the average temperature would be off by 2.3 °C.

**A wrong lengthscale is wrong about its own certainty.** At 24 hours the model believes temperature barely changes within a day. Its error is **2.35 °C**, no better than the average, and its band covers only **31%** of hidden values. At 1 hour the opposite happens: neighboring readings barely inform each other, so error rises to 1.7 °C under a band so wide it covers everything.

**The band widens where data is missing.** At a 5-hour lengthscale, the model's σ is about **0.7 °C** between readings and **2.3 °C** during the 36-hour simulated outage, nearly the prior's full spread. A few lengthscales away from any reading, the GP falls back to the mean and says so.

**What it does not know.** An RBF kernel has no idea that days repeat, so during the outage it draws a flat line where a person would draw a warm afternoon. Adding a periodic kernel would fix that. The kernel is where you put what you know.

**Cost.** The Cholesky factorization takes on the order of `n³` operations. Sixty readings are instant; tens of thousands need approximations such as the Random Fourier Features from the previous mission.
""",
)
