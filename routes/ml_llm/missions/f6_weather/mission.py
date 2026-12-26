META = dict(
    act=6, n=6, year=2022, title="The map is not the planet", tag="Weather forecasting",
    minutes=22, concepts=[], models="FourCastNet, Pangu-Weather, GraphCast, GenCast",
    brief="""
Weather models used to solve physics equations on supercomputers. Since 2022, networks trained on decades of past weather compete with them, and a forecast takes about a minute. They work step by step like a language model: the state now gives the state in six hours, and that goes back in.

The state is a grid of latitude and longitude. A grid is flat, and the planet is not. Write the pieces that know the difference: the **area weights**, a **spherical padding** that wraps around the globe and over the poles, and the **residual rollout**.

### Formula

```math
Latitude area weights (row i = 0 .. H − 1, South Pole to North Pole):
  φ_i = ((i + 0.5) / H) · π − π / 2     ∈ (−π/2, +π/2) radians
  w_i = cos(φ_i) / mean_j(cos(φ_j))     (mean(w) = 1.0)

Area-weighted MSE:
  MSE_area = mean_{..., i, j}( (ŷ_{...,i,j} − y_{...,i,j})² · w_i )
  Why dividing by mean(cos φ) gives exact area-weighted MSE:
    (1 / (H·W)) Σ_{i,j} w_i e_{i,j}² = (Σ_{i,j} cos(φ_i) e_{i,j}²) / (W · Σ_i cos(φ_i))

Spherical padding sphere_pad(x, p) — POLES FIRST, THEN EAST-WEST:
  1. Polar wrap (for any p ≥ 1, with half = W // 2):
       top    = x[:, :, :p].flip(2).roll(half, dims=-1)
       bottom = x[:, :, -p:].flip(2).roll(half, dims=-1)
       x_lat  = cat([top, x, bottom], dim=2)      # (B, C, H + 2p, W)
     Why .flip(2)? Stepping past row 0 across the pole reaches row 0 first (adjacent to border,
     index p − 1), then row 1 (index p − 2), …, so for p > 1 the p rows are in reverse order.
  2. Periodic east-west wrap (applied AFTER polar padding so all four p × p corners wrap too):
       out    = cat([x_lat[..., -p:], x_lat, x_lat[..., :p]], dim=-1)

Residual autoregressive rollout (t = 0 .. steps − 1):
  s_{t+1} = s_t + f_θ(s_t)     (do not mutate the input state in place)
```

### Shapes

```math
lat_weights(n_lat):             → (n_lat,)   with mean 1.0
weighted_mse(pred, target):     (..., H, W) → scalar
sphere_pad(x, p):               (B, C, H, W) → (B, C, H + 2p, W + 2p)
rollout(net, state, steps):     state (B, C, H, W) → (B, steps, C, H, W)
```

Where people slip: forgetting `.flip(2)` when `p > 1` (so the second row beyond a pole sits in the wrong order), or padding east-west before the poles (which leaves the four `p × p` corners mis-aligned).

**This is a toy planet**, not real weather. Heat is carried around by winds that follow simple rules. Real training data (ERA5) takes terabytes.
""",
    refs=[],
    reads=[
          dict(t='GraphCast: Learning Skillful Medium-Range Global Weather Forecasting (Lam et al., 2022)', u='https://arxiv.org/abs/2212.12794', paper=True),
          dict(t='Pangu-Weather: A 3D High-Resolution Model for Fast and Accurate Global Weather Forecast (Bi et al., 2022)', u='https://arxiv.org/abs/2211.02556', paper=True),
          dict(t='Code: GraphCast and GenCast', u='https://github.com/google-deepmind/graphcast'),
    ],
    hints=["Row centres in radians: `(arange(n) + 0.5) / n * pi - pi / 2`. The weight is the cosine, divided by its mean.",
           "For the poles: `x[:, :, :p].flip(2).roll(half, dims=-1)` goes on top, the same with the last `p` rows at the bottom. Pad east and west **after** that, so the corners are right too.",
           "`state = state + net(state)`, append, repeat. Stack along a new axis 1."],
    predict=[dict(id="seam", q="Train the same network with zeros around the map. After one step, how many times larger is its error next to the date line than in the middle of the map?", lo=1, hi=30, step=0.5, start=10, tol=2.5, log=True, unit="×"),
             dict(id="grow", q="Your model on the round planet was trained on single steps. How many times larger is its error after 12 steps than after one?", lo=1, hi=100, step=0.5, start=30, tol=2.5, log=True, unit="×")],
    knobs=[dict(id="finetune", label="Steps in a row for the final tuning", options=[1, 4, 8], default=4)],
    goal="Twelve steps ahead, less than half the error of “nothing changes”.",
    debrief="""
After one step the two networks look alike: an error of about 0.012 on the flat map and 0.008 on the round one. The flaw sits in a few columns at the date line, where the flat network is about three times worse. After 12 steps the difference is **fourfold** (0.21 against 0.05). The wind carries the mistake into the rest of the map, and each step adds a new one. One-step scores hide this kind of bug.

The error grew about 6 times over 12 steps, so roughly half as fast as the number of steps. Tuning on 4 steps in a row takes another tenth or so off at the end. Real weather models use this too, and it has a price: models trained on long rollouts learn to blur, because a blurred storm is punished less than a sharp one in the wrong place. GenCast avoids that by producing many different sharp forecasts.

Two baselines give the numbers a meaning. **“Nothing changes”** is hard to beat for the next hours. **The average state** is what remains when nothing can be predicted. In the long run, “nothing changes” is even worse than the average (0.74 against 0.54), as the numbers above the charts show.

Our toy planet is kind. Its winds follow a simple pattern and small errors do not explode. In the real atmosphere they do, and that is why forecasts beyond about two weeks fail whatever the model.
"""
)
