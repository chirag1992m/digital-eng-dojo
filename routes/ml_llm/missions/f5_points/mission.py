META = dict(
    act=6, n=5, year=2017, title="A cloud has no order", tag="3D point clouds",
    minutes=20, concepts=[], models="PointNet++, Point Transformer, Point-BERT",
    brief="""
A 3D scanner returns a list of points. Save the same object twice and the list may come in another order. A model that reads it like a text sees two different things.

Build the tokens of a point cloud: normalise it isotropically, choose centres that cover the shape with **farthest point sampling (FPS)**, collect the nearest points of each centre in local coordinates, and summarise each group with a symmetric function that ignores order.

### Formula

```math
Isotropic normalisation (one scale factor R for all 3 axes):
  c   = (1 / N) Σ_{i=0}^{N-1} p_i,     p'_i = p_i − c
  R   = max_i ‖p'_i‖₂,                 p̂_i = p'_i / max(R, 10⁻⁶)

Farthest Point Sampling — O(M · N) incremental recurrence (start c₀ = 0):
  d_j^(t) = min( d_j^(t−1),  ‖p̂_j − p̂_{c_{t−1}}‖₂² )     for t = 1 .. M − 1
  c_t     = argmax_j d_j^(t)

Local k-NN grouping (relative coordinates):
  N(c)    = topk_smallest( ‖p̂_j − p̂_c‖₂,  k )
  g_{c,m} = p̂_{N(c)[m]} − p̂_c         (centre sits at local origin (0, 0, 0))

Order-invariant group pooling (PointNet symmetric max):
  t_c = max_{m=0..k-1} φ(g_{c,m})      (elementwise amax over the k points)
```

### Shapes

```math
center_and_scale(xyz):       (B, N, 3) → (B, N, 3)
farthest_points(xyz, k):     (B, N, 3) → (B, k) long     (here k = number of centres to pick)
group(xyz, centers, k):      xyz (B, N, 3), centers (B, C, 3) → (B, C, k, 3)  (here k = neighbours per centre)
pool(features):              (B, C, k, D) → (B, C, D)
```

Where people slip: scaling each axis by itself. That looks tidy and turns a tall box into a cube. Also note the parameter name `k`: in `farthest_points(xyz, k)` it is the number of centres to sample, whereas in `group(xyz, centers, k)` it is the number of nearest neighbours per centre.

The data is generated: 256 points from the surface of one of eight solids, with random proportions, size, place and heading. All stand upright.
""",
    refs=[],
    reads=[
          dict(t='PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation (Qi et al., 2016)', u='https://arxiv.org/abs/1612.00593', paper=True),
          dict(t='PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space (Qi et al., 2017)', u='https://arxiv.org/abs/1706.02413', paper=True),
          dict(t='Point Transformer (Zhao et al., 2020)', u='https://arxiv.org/abs/2012.09164', paper=True),
          dict(t='Code: PointNet++ in PyTorch, sampling and grouping', u='https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/models/pointnet2_utils.py'),
          dict(t="Code: PointNet++, the authors' version", u='https://github.com/charlesq34/pointnet2'),
    ],
    hints=["Subtract the mean over the points. The radius is the largest norm per cloud, one number, used for all three axes.",
           "Keep `dist`, the distance of every point to its nearest chosen centre. After each pick: `dist = torch.minimum(dist, distance to the new centre)`, then `dist.argmax(dim=1)`.",
           "`torch.cdist(centers, xyz).topk(k, largest=False).indices` has shape `(b, c, k)`. Index with `rows[:, None, None]` and subtract `centers[:, :, None]`. For `pool`, take the maximum over the points."],
    predict=[dict(id="flat", q="First the naive way: glue the 256 × 3 numbers together in file order and train an ordinary network. Accuracy with 8 solids?", lo=10, hi=100, step=1, start=80, tol=20, unit="%"),
             dict(id="tip", q="Your model has only seen upright solids. Now they are tipped over at random. Accuracy?", lo=10, hi=100, step=1, start=80, tol=20, unit="%")],
    knobs=[dict(id="points", label="Points per solid", options=[128, 256, 512], default=256)],
    goal="At least 90% of new upright solids are named correctly.",
    debrief="""
With groups of points the task is solved after a few hundred steps. The naive network sees the same numbers and stops at about 54%. For it, every new order of the points is a new object, so it can only learn crude averages.

**Order was the easy symmetry, because we built it in.** Rotation we did not. Tip the solids over and the model falls from 100% to about 37%. All distances inside the object are the same as before, but the coordinates are new. Training on tumbled copies brings it back to about 98%.

That is a choice you will meet with any new kind of data. A symmetry can be **built in** (then it always holds and costs no training) or **taught** with changed copies (then it holds approximately, where the copies reached). Models for molecules often build in rotation. For scenes with a floor, “up” is useful information, and you may not want to throw it away.

Look at the last chart too. With half the points the model still gets about 94%. With a quarter it drops to about 30%: each group takes its 24 nearest points, so with fewer points a “local” patch covers a large part of the object.
"""
)
