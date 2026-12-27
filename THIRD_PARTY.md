# Third-party material

- **Code excerpts and gallery metadata** (`data/refs.json`, `data/gallery.json`): from Sebastian Raschka's
  [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), [reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)
  and [llm-architecture-gallery](https://github.com/rasbt/llm-architecture-gallery), all Apache 2.0. Gallery drawings are linked, not copied.
- **CodeMirror 5** (`web/vendor/`): MIT, licence next to the files.
- **Tiny Shakespeare** (`data/tinyshakespeare.txt`): text in the public domain.
- **Classical ML datasets** (`routes/classical_ml/data/real.npz`): from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/),
  all [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Columns were selected and repacked by `tools/build_real_data.py`; values are otherwise unchanged.
  [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17) (Wolberg, Mangasarian & Street, doi:10.24432/C5DW2B),
  [Wine Quality](https://archive.ics.uci.edu/dataset/186) (Cortez, Cerdeira, Almeida, Matos & Reis, doi:10.24432/C56S3T),
  [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80) (Alpaydin & Kaynak, doi:10.24432/C50P49),
  [Parkinsons](https://archive.ics.uci.edu/dataset/174) (Little, doi:10.24432/C59C74),
  [Bike Sharing](https://archive.ics.uci.edu/dataset/275) (Fanaee-T, doi:10.24432/C5W894),
  [Taiwanese Bankruptcy Prediction](https://archive.ics.uci.edu/dataset/572) (no creators listed, doi:10.24432/C5004D),
  [Restaurant & Consumer Data](https://archive.ics.uci.edu/dataset/232) (Ponce Medellín & González Serna, doi:10.24432/C5DP41).
- **Downloaded on first use to `workspace/cache/`, not part of this folder:** Qwen3-0.6B-Base weights (Apache 2.0) and
  TinyStories (CDLA-Sharing-1.0), both from Hugging Face. [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (MIT).
  ETTh1 from [ETDataset](https://github.com/zhouhaoyi/ETDataset); GitHub does not recognise its licence as a standard one, so read it before you pass the file on.
