# Chapter 13: A smaller vocabulary

**Diagram:** [open the figure](../diagrams/ch13_vocab.html)

**Question:** The chapter 04 model spends most of its parameters on the
vocabulary: at width 128 with the 50,257-token GPT-2 table, the token
embedding and the untied output head are about 12.9M of the 14.56M parameters.
Can a smaller tokenizer give that budget back?

**What changed:** Only the vocabulary settings, in
`smalllm/chapters/ch13_vocab/model.py` (Config, lines 30-32): `vocab_size =
8192` and `tokenizer_path = "data/tokenizer_8k.json"`. The model code is
chapter 04's. The 8,192-token BPE is trained on the corpus and loaded through
`tokenizer_path`; the file is built by `data/prepare_tokenizer.py`.

**Why it works:** Shrinking the vocabulary from 50,257 to 8,192 takes the two
big tables from about 12.9M parameters to about 2.1M, so the whole model gets
roughly 3.9x smaller. The trade is real: each token covers fewer characters,
so the same 512-token window holds less text and a fixed 20M token budget sees
fewer bytes. Cross entropy per token is therefore not comparable across
tokenizers, while bits per byte normalizes the loss by the bytes of text the
tokens represent. That is the small-vocabulary lesson of TinyStories-top-10k
(Eldan and Li, 2023).

**Result:**

| Field | Value |
|---|---|
| Params | 3754240 |
| Val BPB | 0.8636 |
| Uniform BPB | 3.1607 |
| Wall time (s) | 362.7 |
| Train tokens/s | 55135.9 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch13_vocab
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch13_vocab --seed 1 --device cuda`.

**What to notice:** 0.8636 is a hair below the 0.8665 baseline, with 3754240
parameters against 14564945 and 362.7 s against 556.0 s. The uniform BPB is
3.1607, not 3.837, because it is counted per token of this smaller tokenizer.
