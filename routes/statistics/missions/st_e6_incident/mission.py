META = dict(
    act=5, n=6, kind="incident", run_any=True, year=2022,
    title="The feature that seemed to double churn",
    tag="Debug a causal & survival analytics pipeline",
    minutes=18, concepts=["debugging"], models="",
    brief="""
**What we know.** Product launched an opt-in onboarding workflow. In user interviews, customers loved it—yet the analytics dashboard came back alarming: the feature's estimated causal effect flipped **negative**, treated retention looked cut in half, and the IPW sanity check blew up into absurd numbers. Nothing crashed and no NaNs appeared.

Run the experiment first and inspect all three diagnostic charts. Then commit your diagnosis of the headline failure, fix all three silent bugs in the file, and make every test pass.

There are three realistic statistical bugs. One flips the feature's estimated lift from strongly positive to negative. The other two wreck retention estimates and propensity reweighting just as silently.
""",
    refs=[],
    reads=[
        dict(t="Causal Inference: What If — Ch. 6 Graphical Representation of Causal Effects (Hernán & Robins)",
             u="https://www.hsph.harvard.edu/miguel-hernan/causal-inference-book/"),
        dict(t="Collider Bias in Observational Studies (Catalog of Bias)",
             u="https://catalogofbias.org/biases/collider-bias/"),
        dict(t="Nonparametric Estimation from Incomplete Observations (Kaplan & Meier, 1958)",
             u="https://www.jstor.org/stable/2281868"),
    ],
    hints=[
        "Look at the columns inside `estimate_feature_ate(X, A, Y, collider)`. Which variable is measured *after* both treatment `A` and outcome `Y`, and what happens as its feedback knob increases?",
        "In `median_survival_estimate(times, events)`, check what happens to all users with `events == 0` (right-censored users who are still retained at the end of the window).",
        "In `weighted_ipw(Y, A, e)`, check what happens to `A * Y / e` when a single user has propensity `e = 0.002`—and compare raw Horvitz–Thompson against clipped, Hájek-normalized weights.",
    ],
    predict=[
        dict(id="cause",
             q="Which bug makes a helpful feature look like it sharply hurts the outcome?",
             options=[
                 "Conditioning on a post-treatment collider reverses the estimated treatment effect",
                 "The treatment and control labels are swapped inside the regression",
                 "Dropping right-censored users flips the sign of the feature ATE",
                 "Propensity clipping biases the ATE from positive to negative",
             ]),
    ],
    knobs=[
        dict(id="collider_strength", label="Collider feedback strength",
             options=[0.5, 1.4, 2.5], default=1.4),
    ],
    debrief="""
Every one of these three bugs compiles cleanly, returns finite floats, and passes a casual SQL or code review—yet destroys product decisions:

**1. Conditioning on a post-treatment collider (`estimate_feature_ate`).** Adding `collider` (e.g., post-launch support engagement driven by *both* feature adoption and outcome) into the regression controls opens a non-causal path $A \\rightarrow C \\leftarrow Y$. Watch the sweep chart: at strength `0.0` the regression is near `+2.0`, and as collider feedback rises, the estimated effect plunges past zero into negative territory. The fix: adjust **only** for pre-treatment confounders `X`.

**2. Dropping right-censored users (`median_survival_estimate`).** Filtering to `times[events == 1]` throws away every retained customer who hadn't churned yet, slicing the reported median survival by more than 40%. The fix: compute the Kaplan–Meier product-limit survival curve $S(t)$ keeping censored users in the risk set until censoring, and take the first time $S(t) \\le 0.5$.

**3. Raw unclipped Horvitz–Thompson IPW (`weighted_ipw`).** Dividing by unclipped propensities `e ≈ 0.002` assigns weight `500` to a single row, and without Hájek normalization the weights do not even sum to `n`. Clipping propensities to `[0.05, 0.95]` and dividing by the sum of weights stabilizes the estimate immediately.

**On real data.** The survival bug on real patients: among people with severe heart failure, the broken code reports a median survival of **66 days** because it drops everyone still alive at last contact. Kaplan-Meier gives **135 days**. Clipping has a price as well. In Berkeley's 1973 admissions, one department really had only 4.3% women, and clipping at 5% moves the weighted gap from **4.3** to **3.8** points. (Collider bias stays simulated, since only then is the true effect known.)
""",
)
