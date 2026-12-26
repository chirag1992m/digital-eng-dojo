META = dict(
    act=1, n=1, year=2019, title="Merge rules", tag="Byte pair encoding",
    minutes=15, concepts=["bpe"], models="GPT-2, Llama 3, Qwen3",
    brief="""
GPT-2, Llama 3 and Qwen3 all start with the same loop: count neighbouring pairs, merge the most frequent one, repeat.

Write it on raw bytes. Training is the easy half. The trap is `encode`: when several merges are possible, the one **learned first** must win. Scanning left to right and taking any known pair also produces valid tokens, but not the ones the model was trained on.

Then compare tokenizers fairly. Cross-entropy per token cannot do it, because the tokens are not the same size.
""",
    refs=[dict(repo="LLMs-from-scratch", path="ch02/05_bpe-from-scratch/bpe-from-scratch-simple.ipynb", symbol="class BPETokenizerSimple", note="A readable version. It merges any known pair from left to right. Your encode follows merge order, as GPT-2 does."),
          dict(repo="LLMs-from-scratch", path="ch02/05_bpe-from-scratch/bpe-from-scratch.ipynb", symbol="class BPETokenizerSimple", note="The full version. It can load the original GPT-2 merges.")],
    reads=[dict(t="Implementing a BPE Tokenizer From Scratch", u="https://sebastianraschka.com/blog/2025/bpe-from-scratch.html"),
           dict(t="Neural Machine Translation of Rare Words with Subword Units", u="https://arxiv.org/abs/1508.07909")],
    hints=["`Counter(zip(ids, ids[1:]))` counts all pairs. `most_common(1)` gives the winner.",
           "In `merge`, use a `while` loop and jump by 2 after a match. A `for` loop over pairs lets one token take part in two merges.",
           "In `encode`, look at the pairs that are present, pick the one with the smallest `merges[pair]`, merge it everywhere, and repeat until no pair is in `merges`."],
    predict=[dict(id="bpt", q="We train your tokenizer up to 1,024 entries (768 merges). How many **bytes per token** does it reach on held-out Shakespeare?", lo=1, hi=5, step=0.05, start=3, tol=1.0, unit="bytes"),
             dict(id="ce", q="The byte-level model ends near 1.56 nats per **token**. Where does the model with 1,024 entries end, in nats per token?", lo=0.5, hi=7, step=0.05, start=1.5, tol=1.2, unit="nats")],
    knobs=[dict(id="max_vocab", label="Largest vocabulary", options=[512, 1024, 2048], default=1024)],
    goal="At vocabulary 512: at least 1.75 bytes per token, and no worse than 0.05 bits per byte against raw bytes.",
    debrief="""
Loss per token goes **up** with the vocabulary, because each guess now covers more text. Divide by bytes per token and the picture changes: early in training the larger vocabularies are ahead, since every step reads more text.

Then the bytes-only model catches up, and at 1,024 entries the curve turns around. Look at the overfitting chart. Tiny Shakespeare has 1 MB. With longer tokens, 800 steps pass over it many more times, and each rare token is seen less often. Large vocabularies pay off when there is enough text to feed them. Llama 3 uses 128K entries, on trillions of tokens.

Two habits to keep: compare tokenizers in bits per byte, and never compare perplexity between models with different tokenizers.
""")
