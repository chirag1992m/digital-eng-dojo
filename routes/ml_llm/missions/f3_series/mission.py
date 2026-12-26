META = dict(
    act=6, n=3, year=2023, title="Ninety-six hours ahead", tag="Time-series forecasting",
    minutes=20, concepts=[], models="PatchTST, TimesFM, Chronos, Moirai",
    brief="""
A sensor has no vocabulary. Its values drift, and the next sensor uses another unit. Modern forecasters handle this with three simple steps: scale **every window by itself** (RevIN), cut it into **right-aligned patches**, and predict **quantiles** instead of one number.

Implement the scaling and its inverse, the patches, and the pinball loss.

### Formula

```math
RevIN normalize (per window i):
  μ_i = (1 / T) Σ_{t=0}^{T-1} x_{i,t}
  σ_i = √( (1 / T) Σ_{t=0}^{T-1} (x_{i,t} − μ_i)² ) + ε     (unbiased=False; ε added outside √)
  z_{i,t} = (x_{i,t} − μ_i) / σ_i

RevIN denormalize:
  ŷ = y · σ + μ                  (if y is 3-D (B, H, Q), unsqueeze μ, σ to (B, 1, 1))

Right-aligned patching (length L, stride S):
  n     = ⌊(T − L) / S⌋ + 1
  start = T − (L + (n − 1) · S)  (drop oldest leftover steps 0 .. start − 1)
  patch_k = x[:, start + k·S : start + k·S + L]

Pinball (quantile) loss for quantile q ∈ (0, 1):
  miss = target[..., None] − pred         (broadcast: (B, H, 1) − (B, H, Q) → (B, H, Q))
  ρ_q(miss) = max( q · miss,  (q − 1) · miss )
            = { q · |miss|       if target ≥ pred  (too low)
              { (1 − q) · |miss| if target < pred  (too high)
  loss = mean of ρ_q(miss) over (B, H, Q)
```

Why pinball loss finds the `q`-th quantile: setting the derivative of `E[ρ_q(Y − ŷ)]` to zero gives `−q · P(Y > ŷ) + (1 − q) · P(Y < ŷ) = 0`, which simplifies to `P(Y ≤ ŷ) = q`.

### Shapes

```math
normalize(x, eps=1e-5):             x (B, T) → z (B, T), mean (B, 1), std (B, 1)
denormalize(y, mean, std):          y (B, H) or (B, H, Q), mean/std (B, 1) → same shape as y
make_patches(x, length, stride):    x (B, T) → (B, n, length)
quantile_loss(pred, target, q):     pred (B, H, Q), target (B, H), quantiles (Q,) → scalar
```

Where people slip: 336 hours cut into patches of 50 leave 36 hours over. Drop them at the wrong end and the model never sees the last day and a half, which matters most.

The data is ETTh1: two years of hourly readings from an electrical transformer in China (the machine, not the network). Two weeks in, four days out.
""",
    refs=[],
    reads=[
          dict(t='Reversible Instance Normalization for Accurate Time-Series Forecasting (Kim et al., ICLR 2022 — RevIN)', u='https://openreview.net/forum?id=cGDAkQo1C0p', paper=True),
          dict(t='A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (Nie et al., 2022 — PatchTST)', u='https://arxiv.org/abs/2211.14730', paper=True),
          dict(t='Are Transformers Effective for Time Series Forecasting? (Zeng et al., 2022 — DLinear)', u='https://arxiv.org/abs/2205.13504', paper=True),
          dict(t='A Decoder-Only Foundation Model for Time-Series Forecasting (Das et al., 2023 — TimesFM)', u='https://arxiv.org/abs/2310.10688', paper=True),
          dict(t='Chronos: Learning the Language of Time Series (Ansari et al., 2024)', u='https://arxiv.org/abs/2403.07815', paper=True),
          dict(t='Code: the PatchTST backbone', u='https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/layers/PatchTST_backbone.py'),
          dict(t='Code: DLinear, the simple rival', u='https://github.com/cure-lab/LTSF-Linear/blob/main/models/DLinear.py'),
    ],
    hints=["`mean(dim=1, keepdim=True)`, and `std(..., unbiased=False) + eps`. For a forecast `(b, h, q)` the two need one more axis at the end.",
           "`n = (t - length) // stride + 1` patches use `length + (n - 1) * stride` values. Start so that they end at the last one, then `unfold(1, length, stride)`.",
           "`miss = target[..., None] - pred`, then `torch.maximum(q * miss, (q - 1) * miss)`. One of the two is always the positive one."],
    predict=[dict(id="gain", q="The simplest forecast repeats the last 24 hours four times. By how much does the patch transformer reduce its squared error?", lo=0, hi=90, step=1, start=55, tol=15, unit="%"),
             dict(id="cover", q="The model learned a 10% and a 90% line. How many of the true values fall between them, on the last four months of data?", lo=30, hi=100, step=1, start=80, tol=10, unit="%")],
    knobs=[dict(id="patch", label="Patch length", options=[8, 16, 48], default=16)],
    goal="At least 10% less squared error than repeating the last day.",
    debrief="""
The transformer beats “same as yesterday” by about a quarter. Now look at the **linear map**: one matrix from 336 hours to 96, no attention, trained in seconds. It is just as good (0.378 to 0.380 against 0.379 to 0.393 in our runs). One caveat: it was trained on squared error, which is what we measure, and the transformer on quantiles.

This is a known embarrassment. In 2022 a paper showed that linear models beat the elaborate forecasting transformers of the time. Patches and window scaling, published soon after, brought transformers back into the race. **Always run the simple baseline.** One dataset of this size does not need a transformer. The case for them is a single model trained on very many series that can forecast a new one without training, as TimesFM and Chronos do.

**The band is too narrow.** Usually about 72% of the true values fall inside instead of 80%. The model learned the spread of one year, and the test months are different. The 80% was a promise about the training data. Anyone who plans with such a band should count this on fresh data, and correct it.

Scaling each window helped a little in most runs (0.38 against 0.40), but with patches of 48 it did not. We had already standardised the whole series, so the effect is small here. It matters more when the levels of the series really differ.
"""
)
