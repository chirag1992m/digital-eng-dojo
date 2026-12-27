META = dict(
    act=5, n=3, year=1994, title="Confounders, colliders, and propensity weights",
    tag="Backdoor, IPW & Doubly Robust AIPW",
    minutes=18, concepts=["causal_aipw"],
    models="DoWhy, EconML, R WeightIt / tmle, observational healthcare & tech analytics",
    brief="""
In observational data, treated and untreated units differ **before** treatment begins. A naive difference in means mixes the causal effect with confounding bias. Yet throwing every available column into a regression is just as dangerous: conditioning on a **post-treatment collider** opens a spurious path and can flip the sign of a real effect.

Implement four core observational causal estimators in pure NumPy:

1. `naive_ate(Y, A)`: unadjusted difference in means $\\bar Y_1 - \\bar Y_0$.
2. `ipw_hajek(Y, A, e, clip=0.02)`: stabilized **Hájek** inverse probability weighted ATE with propensity clipping.
3. `outcome_regression_ate(X, A, Y)`: T-learner outcome regression fitting separate linear models on $A=1$ and $A=0$, returning `(ate, mu1, mu0)` averaged across all units.
4. `aipw_ate(Y, A, e, mu1, mu0, clip=0.02)`: the Robins–Rotnitzky–Zhao **Doubly Robust AIPW** estimator and its influence-function standard error `(ate, se)`.
""",
    refs=[],
    reads=[
        dict(t="Causal Inference: What If (Hernán & Robins)",
             u="https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/"),
        dict(t="Causal Inference for The Brave and True (Matheus Facure)",
             u="https://matheusfacure.github.io/python-causality-handbook/"),
        dict(t="The Book of Why (Pearl & Mackenzie)",
             u="https://bayes.cs.ucla.edu/WHY/"),
        dict(t="Estimation of Regression Coefficients When Some Regressors Are Not Always Observed (Robins, Rotnitzky & Zhao, 1994)",
             u="https://www.jstor.org/stable/2290910"),
    ],
    hints=[
        "For `ipw_hajek`, clip `e_c = np.clip(e, clip, 1.0 - clip)`, set `w1 = A / e_c` and `w0 = (1 - A) / (1 - e_c)`, and divide each weighted sum by its own weight sum (`sum(w1)`, `sum(w0)`).",
        "For `outcome_regression_ate`, prepend an intercept column of ones to `X`, fit separate `np.linalg.lstsq` models on `A == 1` and `A == 0`, predict `mu1` and `mu0` on ALL rows, and return `(mean(mu1 - mu0), mu1, mu0)`.",
        "For `aipw_ate`, compute per-unit pseudo-outcomes `psi = (mu1 - mu0) + A * (Y - mu1) / e_c - (1 - A) * (Y - mu0) / (1 - e_c)`; the estimate is `mean(psi)` and its SE is `std(psi, ddof=1) / sqrt(n)`.",
    ],
    predict=[
        dict(id="aipw_ate",
             q="True causal ATE is `2.00`. Under outcome-model misspecification (default knob), what ATE does **Doubly Robust AIPW** recover?",
             lo=-0.5, hi=4.5, step=0.1, start=1.2, tol=0.5, unit="ATE"),
        dict(id="collider_ate",
             q="If an analyst mistakenly adds the post-treatment **collider** to the outcome regression controls alongside `X`, what ATE do they estimate?",
             lo=-1.5, hi=3.5, step=0.1, start=1.5, tol=0.6, unit="ATE"),
    ],
    knobs=[
        dict(id="misspec", label="Misspecified nuisance model",
             options=["none", "outcome", "propensity"], default="outcome"),
    ],
    goal="AIPW recovers the true ATE (2.00) within ±0.25 across misspecification, while naive and collider-adjusted estimates err by > 1.0.",
    debrief="""
Look at the two headline surprises in causal inference:

1. **Double Robustness works like a safety net.** When the outcome model is misspecified (`misspec="outcome"`), pure outcome regression fails badly—yet AIPW uses the correctly specified propensity weights to correct the residual bias `(Y - mu)` and lands right on `2.00`. Flip the knob to `misspec="propensity"`: now IPW fails badly, while AIPW leans on the correct outcome model and *still* lands on `2.00`! AIPW is consistent whenever **either** nuisance model is right, and semiparametrically efficient when both are.
2. **More controls can make bias worse.** In a DAG, a confounder sits on a backdoor path $A \\leftarrow X \\rightarrow Y$ and *must* be adjusted for. A **collider** sits downstream of both treatment and outcome ($A \\rightarrow C \\leftarrow Y$). Conditioning on $C$ creates a spurious negative correlation between $A$ and $Y$—flipping a strong positive `+2.00` effect all the way to negative! Never control for variables measured after treatment without drawing the DAG first.

**On real data.** In Berkeley's 1973 admissions, women were admitted **14 points** less often than men. Weighting both sexes to the same mix of departments turns that into **+4.3 ± 3.6** points in women's favour. All three estimators agree because department is the only covariate. Read it carefully: department comes *after* sex and is not a confounder, so this is not a total causal effect. It says the gap arose from where people applied, and says nothing about why.
""",
)
