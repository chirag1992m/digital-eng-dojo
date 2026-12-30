META = dict(
    act=1, n=5, year=1978, title="Polynomials, splines, and feature crosses", tag="Runge's phenomenon, splines & crosses",
    minutes=15, concepts=["features"], models="Used in: GAMs, credit scorecards, ad click models",
    brief="""
A linear model can only draw straight lines, but it does not care what you feed it. Give it better **features** and the same least-squares solver fits curves and interactions.

Bike rentals in Washington DC show why this matters. Demand spikes at 8am and 6pm, but only on **working days**. The number `hour` alone cannot express either fact: it explains about 25% of the variation in held-out weeks.

You will build four feature maps:

1. **Polynomials** `[x, x², …, x^d]`. Simple, but global: every coefficient affects the whole curve.
2. **Cubic splines** `[x, x², x³, (x − k₁)₊³, …]`. Each hinge switches on at its knot, so the curve bends locally and stays smooth.
3. **Gaussian bumps** `exp(−γ (x − c)²)`.
4. **Feature crosses**: bin two columns and give every (bin, bin) pair its own indicator, so a linear model can learn "8am *and* working day".

The first chart uses Runge's function `1 / (1 + 25x²)`, a classic trap for high-degree polynomials. The bike charts use real data.
""",
    refs=[],
    reads=[
        dict(t="Google ML Crash Course: Feature crosses", u="https://developers.google.com/machine-learning/crash-course/categorical-data/feature-crosses"),
        dict(t="Hastie, Tibshirani & Friedman, ESL Ch. 5: Basis Expansions and Regularization", u="https://hastie.su.domains/ElemStatLearn/"),
        dict(t="James et al., ISLP Ch. 7: Moving Beyond Linearity", u="https://www.statlearning.com/"),
    ],
    hints=[
        "Broadcast instead of looping: `x[:, None] ** np.arange(1, degree + 1)[None, :]` builds the polynomial matrix, and `x[:, None] - knots[None, :]` gives every point-knot difference at once.",
        "A truncated cube is `np.maximum(0.0, x - k) ** 3`. Clip before cubing, otherwise points left of the knot get negative values.",
        "For the cross, count edges below each value with `np.searchsorted(edges, x, side=\"left\")`, combine as `b0 * n_bins + b1`, then set one entry per row to 1. Return the edges so test rows reuse them.",
    ],
    predict=[
        dict(id="poly_err", q="A degree-13 polynomial passes exactly through 14 evenly spaced points on Runge's function, whose values lie between 0 and 1. What is its **largest error** between those points?", lo=0.0, hi=2.0, step=0.05, start=0.1, tol=0.5, unit=""),
        dict(id="cross_r2", q="A linear model on one-hot hour plus a working-day flag explains 62% of bike rental variation in held-out weeks. What R² does it reach once you **cross** hour with working day?", lo=50.0, hi=100.0, step=1.0, start=90.0, tol=12.0, unit="%"),
    ],
    knobs=[dict(id="degree", label="Polynomial degree", options=[5, 9, 13], default=13)],
    goal="Show the degree-13 polynomial's worst error is over 5× the spline's, and that the hour × working day cross adds at least 3 points of held-out R² on real bike rentals.",
    debrief="""
**High-degree polynomials fail between the points.** The degree-13 polynomial hits all 14 points and still misses by **~1.06** near the ends of the interval, more than the whole range of the function. A cubic spline with just 8 basis functions stays within **0.007**. Each spline knot affects only the curve to its right, so a sharp peak in the middle does not cause swings at the edges. Try the knob: degree 9 does better than degree 13 here.

**On real data.** A degree-5 polynomial smears the morning rush across the whole morning: it predicts 13.6 (in √rentals) at 8am when the true mean is 21.3. The 11-knot spline predicts 20.6.

**Crosses let a linear model express "and".** With hour as a plain number, held-out R² is **25%**. One-hot hour lifts it to **62%**, but the shape of the day is still the same on Sundays and Mondays. Crossing hour with working day gives each its own daily curve and reaches **73%**.

**Crosses have a cost.** The XOR chart (simulated) shows that bins must line up with the real boundary: 4 bins split at zero and score 99%, while 5 bins straddle it and drop to 82%. Every cross also multiplies the number of parameters, so rare cells need regularization or more data.
""",
)
