META = dict(
    act=6, n=3, year=2023, title="Ninety-six hours ahead", tag="Time-series forecasting",
    minutes=20, concepts=[], models="PatchTST, TimesFM, Chronos, Moirai",
    brief="""
A sensor has no vocabulary. Its values drift, and the next sensor uses another unit. Modern forecasters handle this with three simple steps: scale **every window by itself**, cut it into **patches**, and predict **quantiles** instead of one number.

Implement the scaling and its inverse, the patches, and the pinball loss.

Where people slip: 336 hours cut into patches of 50 leave 36 hours over. Drop them at the wrong end and the model never sees the last day and a half, which matters most.

The data is ETTh1: two years of hourly readings from an electrical transformer in China (the machine, not the network). Two weeks in, four days out.
""",
    refs=[],
    reads=[dict(t="Code: the PatchTST backbone", u="https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/layers/PatchTST_backbone.py"),
           dict(t="Code: DLinear, the simple rival", u="https://github.com/cure-lab/LTSF-Linear/blob/main/models/DLinear.py"),
           dict(t="A Time Series is Worth 64 Words (PatchTST)", u="https://arxiv.org/abs/2211.14730"),
           dict(t="Are Transformers Effective for Time Series Forecasting?", u="https://arxiv.org/abs/2205.13504"),
           dict(t="A decoder-only foundation model for time-series forecasting", u="https://arxiv.org/abs/2310.10688"),
           dict(t="Chronos", u="https://arxiv.org/abs/2403.07815")],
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
