META = dict(
    act=6, n=2, year=2023, title="Teach it to see", tag="Vision-language model",
    minutes=20, concepts=[], models="LLaVA, Qwen-VL, Gemma 3 and many others use this layout",
    brief="""
You have a language model that answers questions about a small board, as long as the board is **written in words**: `red disc`, `blue ring`. You have a vision encoder that recognises things in pictures. The two were trained apart and both are frozen.

Connect them. Write the **projector**, splice its output where the text has `<image>` placeholders, and build targets that score only the answer. Even though the language model weights are frozen (`requires_grad=False`), autograd still propagates `∂L/∂H` back through the frozen layers to update the projector.

### Formula

```math
Projector (2-layer MLP):  V = W₂ · GELU(W₁ F + b₁) + b₂     (hidden dim = text_dim)
Multimodal merge:         H[i, t] = V[i, k]                 if ids[i, t] == image_token (k-th hole in row i)
                                  = E_tok[ids[i, t]]        otherwise
Answer-only targets:      targets[i, j] = ids[i, j + 1]     if j ≥ answer_start − 1
                                        = ignore_index      if j < answer_start − 1
Gradient path:            ∂L/∂θ_proj = (∂L/∂H) · (∂H/∂θ_proj)   (flows through frozen LM!)
```

### Shapes

```math
Projector(vision_dim, text_dim):
  features (B, N, vision_dim) → Linear(vision_dim, text_dim) → GELU → Linear(text_dim, text_dim) → (B, N, text_dim)
merge(word_vectors, image_vectors, ids, image_token):
  word_vectors (B, T, D), image_vectors (B, N, D), ids (B, T) → out (B, T, D)
answer_targets(ids, answer_start, ignore_index=-100):
  ids (B, T) → targets (B, T − 1)
```

Where people slip:
- `out[hole] = image_vectors.reshape(-1, D).to(out.dtype)` consumes image vectors as one flat stream across the whole batch. If row 0 has `N − 1` placeholders and row 1 has `N + 1`, the total still equals `2N` and row 0's last patch silently slides into row 1. Assert the placeholder count **per row**, cast with `.to(out.dtype)` for mixed precision, and `.clone()` `word_vectors` so you never mutate inputs in place.
- Logit index `j` predicts `ids[:, j + 1]`, so the first answer token `ids[:, answer_start]` sits at target index `answer_start - 1`. Clone `ids[:, 1:]` before masking.

The pictures are generated: a 4 × 4 board with two coloured shapes, plus noise.
""",
    refs=[],
    reads=[
          dict(t='Visual Instruction Tuning (Liu et al., 2023 — LLaVA)', u='https://arxiv.org/abs/2304.08485', paper=True),
          dict(t='Raschka: Understanding Multimodal LLMs', u='https://magazine.sebastianraschka.com/p/understanding-multimodal-llms'),
          dict(t='Code: where LLaVA merges image and text', u='https://github.com/haotian-liu/LLaVA/blob/main/llava/model/llava_arch.py'),
    ],
    hints=["`nn.Sequential(nn.Linear(vision_dim, text_dim), nn.GELU(), nn.Linear(text_dim, text_dim))`.",
           "`hole = ids == image_token` is a boolean `(b, t)`. Compare `hole.sum(1)` with the number of image vectors, clone the word vectors, then assign with `out[hole] = ...`.",
           "The target at index `i` is the token `i + 1`. The first answer token therefore sits at target index `answer_start - 1`. Everything before that becomes -100."],
    predict=[dict(id="proj", q="Only the projector is trained, about 3% of all parameters. The frozen language model has never received anything but words. How many answers are right?", lo=0, hi=100, step=1, start=55, tol=20, unit="%"),
             dict(id="blind", q="Now every question gets the picture of another question. Four answers are possible per question. How many are right?", lo=0, hi=100, step=1, start=50, tol=12, unit="%")],
    knobs=[dict(id="tune", label="What is trained", options=["projector", "projector and language model"], default="projector")],
    goal="At least 90% of the questions about new pictures are answered correctly.",
    debrief="""
All answers are right in our runs, although not one weight of the language model changed. It had already learned the reasoning (find the left object, name its colour) from boards in words. The projector only had to **translate**.

How it does so is visible in the metric “nearest word”. For patches with an object, the closest word embedding is nearly always the right one, such as `red disc`. Nobody trained for that. The frozen model accepts words, so making a patch look like its word is the easy way out.

The test with the **wrong picture** belongs in every multimodal evaluation. Ours falls to 25%, which is guessing, so the answers do come from the image. On real datasets the score often stays well above guessing, because many questions can be answered without looking: bananas are usually yellow.

What our toy hides: here every patch shows one whole object, and there is a word for each of them. Real pictures contain things that no single word describes, so the language model is usually tuned as well. Try the other setting of the knob. It changes nothing here because there is nothing left to gain.

The same recipe works for other senses. Replace the vision encoder by an audio encoder and you have a model that listens.
"""
)
