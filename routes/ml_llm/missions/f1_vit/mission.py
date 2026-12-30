META = dict(
    act=6, n=1, year=2020, title="Sixteen words of boot", tag="Vision transformer",
    minutes=20, concepts=[], models="ViT, CLIP, and the vision half of most multimodal LLMs",
    brief="""
A transformer takes a list of vectors. It never asked for words. Cut an image into squares, flatten each one, project it, and the blocks you know from the first acts can read pictures.

Implement `patchify`, a 2D sinusoidal position code with separate halves for **row and column**, and the forward pass. The encoder you get is the GPT block without the causal mask: a picture has no future to hide.

### Formula

```math
Patch count:    N = (H / p) · (W / p)       (full attention cost ∝ N² ∝ p⁻⁴)
Patch tokens:   X₀ = Patchify(I) · W_E + P  ∈ ℝ^(B × N × D)
2D sin/cos:     P[i] = [ axis(r_i, D/2) ‖ axis(c_i, D/2) ]    (D divisible by 4)
                axis(pos, d) = [ sin(pos · ω_k), cos(pos · ω_k) ],  ω_k = 10000^(-2k/d)
Class logits:   logits = Head( (1 / N) Σ_{i=0}^{N-1} Encoder(X₀)[:, i] )
```

### Shapes

```math
images:   (B, C, H, W)
  → reshape:                  (B, C, H/p, p, W/p, p)
  → permute(0, 2, 4, 1, 3, 5): (B, H/p, W/p, C, p, p)
  → reshape:                  (B, N, C · p²)         patches in reading order (row slow, col fast)
  → embed + pos:              (B, N, D)
  → encoder (bidirectional):  (B, N, D)
  → mean(dim=1) → head:       (B, D) → (B, classes)
```

Where people slip: a `reshape` straight to `(b, n, c * p * p)` has the right shape and the wrong pixels. It cuts horizontal strips, not squares. Nothing crashes.

The data is Fashion-MNIST: 28 × 28 grey pictures of clothes, 10 classes.
""",
    refs=[],
    reads=[
          dict(t='An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., 2020 — ViT)', u='https://arxiv.org/abs/2010.11929', paper=True),
          dict(t='Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021 — CLIP)', u='https://arxiv.org/abs/2103.00020', paper=True),
          dict(t="Code: ViT, the authors' version in JAX", u='https://github.com/google-research/vision_transformer/blob/main/vit_jax/models_vit.py'),
          dict(t='Code: a compact ViT with 2D positions in PyTorch', u='https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/simple_vit.py'),
    ],
    hints=["Reshape to `(b, c, h // p, p, w // p, p)`. The axes are now channel, block row, pixel row, block column, pixel column.",
           "`permute(0, 2, 4, 1, 3, 5)` puts the block row and block column first. Then one more `reshape`.",
           "Row numbers in reading order are `arange(rows).repeat_interleave(cols)`, column numbers `arange(cols).repeat(rows)`. Join `axis(r, dim // 2)` and `axis(c, dim // 2)`."],
    predict=[dict(id="nopos", q="Remove the positions, so the model sees a bag of patches (4 × 4 pixels each). How many points of test accuracy does it lose?", lo=0, hi=50, step=0.5, start=20, tol=5, unit="points"),
             dict(id="big", q="Patches of 14 × 14 leave only 4 tokens per picture. Test accuracy (10 classes)?", lo=10, hi=100, step=1, start=55, tol=8, unit="%")],
    knobs=[dict(id="patch", label="Patch size", options=[2, 4, 7], default=4)],
    goal="At least 86% on the 10,000 test images.",
    debrief="""
Two surprises in our runs.

**Losing the positions costs only about 3 points** (88 to 89% against 85 to 86%). A bag of 4 × 4 patches still says a lot about clothes: textures, edges, how much is dark. Set the patch size to 2 and the loss grows to 8 points, because a 2 × 2 patch means little without its place.

**Four tokens are as good as 49** (about 89% both). Each 14 × 14 patch holds 196 pixels, and one matrix sees them all at once. These pictures are small and centred, so a quarter of the image always shows the same part of the garment. Do not carry that over to photos, where objects move around and small details count.

For real images the patch size is mostly a budget: half the patch size means four times the tokens and, for full attention, about sixteen times the attention work. That is why pictures are expensive in multimodal models.

Convolutional networks score higher on this dataset. A ViT has to learn from data that neighbouring pixels belong together, so it shines with far more images than the 60,000 here.
"""
)
