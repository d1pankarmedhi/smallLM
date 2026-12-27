# Chapter 13: A smaller vocabulary

**Diagram:** [open the figure](../diagrams/ch13_vocab.html)

## First principles

A tokenizer turns text into tokens: integers that index a fixed vocabulary.
The model looks up each token in an embedding table of shape
`(vocab_size, n_embd)`, so token id 7 with `n_embd = 128` becomes a
128-number vector. The output head maps the final vector to `vocab_size`
logits; softmax turns logits into probabilities, and cross entropy loss is
`-log p(correct token)` averaged over positions. A batch of 16 sequences of
512 tokens has shape `(16, 512)` and logits `(16, 512, 50257)`.

In chapter 04 the vocabulary is 50,257. The embedding table holds
50,257 x 128 = 6,432,896 parameters; the untied head holds 128 x 50,257 =
6,432,896 weights plus 50,257 biases, or 6,483,153. The two tables are
12,916,049 of the 14,564,945 parameters, about 88.7%.

An 8,192 vocabulary gives most of it back: the embedding holds 8,192 x 128 =
1,048,576 parameters and the head 1,056,768, so the pair is 2,105,344 and the
whole model is 3,754,240, 3.9x smaller. Cross entropy per token is not
comparable between tokenizers, because a token is not a fixed amount of text.
Bits per byte (BPB) divides nats per token by `ln 2` and by the measured bytes
per token, so it scores text rather than token ids.

## The idea

Keep chapter 04's model code and change only the tokenizer. The Config sets
`vocab_size = 8192` and `tokenizer_path = "data/tokenizer_8k.json"`. The BPE
tokenizer is trained on the corpus by `data/prepare_tokenizer.py`, starting
from 256 raw bytes and merging frequent pairs up to 8,192 entries. This is the
small-vocabulary lesson of TinyStories-top-10k
(Eldan and Li, 2023): at tiny scale a vocabulary near 10k can work, and the
parameter savings are large.

## Step by step

1. Build the tokenizer with `python data/prepare_tokenizer.py --vocab-size
   8192 --out data/tokenizer_8k.json`.
2. Tokenize the corpus. `budget_tokens = 20,000,000`, `batch_size = 16` and
   `context_size = 512` still give 16 x 512 = 8,192 tokens per step and 2,441
   steps.
3. Run the same 8-block transformer as chapter 04, now over 8,192 classes.
4. Score with BPB using 4.113 bytes per token:

```
loss_per_token = cross_entropy(logits.view(-1, 8192), targets.view(-1))
bpb            = (loss_per_token / ln 2) / bytes_per_token    # 4.113 here
```

At step 2,441 the validation loss is 2.46191 nats per token, and
2.46191 / 0.6931 / 4.113 = 0.8636 BPB.

## What changed in the code

Only `smalllm/chapters/ch13_vocab/model.py`, Config lines 30-32: `vocab_size
= 8192` and `tokenizer_path = "data/tokenizer_8k.json"`. The model is
chapter 04's. The training harness tokenizes with the configured tokenizer and
reads `vocab_size` from the config, so the embedding, head and cross entropy
all resize together. Parameters drop from 14,564,945 to 3,754,240.

## Result

| Field | Value |
|---|---|
| Params | 3754240 |
| Val BPB | 0.8636 |
| Uniform BPB | 3.1607 |
| Wall time (s) | 362.7 |
| Train tokens/s | 55135.9 |
| Device | Tesla T4 |

0.8636 BPB is 0.0029 below the 0.8665 baseline, with 3,754,240 parameters
against 14,564,945 and 362.7 s against 556.0 s. The gap is larger than the
0.0008 seed std, but this is one seed against a three-seed mean. Measured
bytes per token is 4.113 against 4.0701, so the same 20M tokens cover slightly
more text. What should change the reader's mind: repeated seeds, or a
comparison at equal bytes seen.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch13_vocab
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch13_vocab --seed 1 --device cuda`.

## What to notice

The uniform BPB changes from 3.837 to 3.1607 for a reason unrelated to quality.
A uniform guess over 8,192 tokens costs log2(8,192) = 13 bits per token; over
50,257 tokens it costs log2(50,257) = 15.62 bits, and the smaller tokenizer's
tokens average 4.113 bytes against 4.0701. The 8k baseline is
easier only because its alphabet is smaller.

Parameter count is the real win: 3.9x smaller at almost identical BPB and
1.5x faster. The 50,257 table dominates only because `n_embd = 128` and
`n_layer = 8` are small; as width grows, the tables grow linearly while
attention and MLP costs grow with `n_embd^2`.

## Paper

- Sennrich, Haddow and Birch (2016), "Neural Machine Translation of Rare Words with Subword Units", https://arxiv.org/abs/1508.07909. Introduces byte pair encoding (BPE) as a subword segmentation for neural machine translation, so rare and unseen words are represented as sequences of smaller units. The paper reports gains of 1.1 and 1.3 BLEU over a back-off dictionary baseline on WMT 15 English-German and English-Russian.
- Tao et al. (2024), "Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies", https://arxiv.org/abs/2407.13623. Studies vocabulary size as a scaling variable over 33M to 3B parameter models and concludes that the compute-optimal vocabulary size grows with the compute budget; it predicts an optimal vocabulary of at least 216K for Llama2-70B against its 32K. That is the large-model direction of the trade; chapter 13 measures the small-model end.
- Eldan and Li (2023), "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?", https://arxiv.org/abs/2305.07759. Trains coherent models below 10M parameters on synthetic short stories. The paper keeps only the top 10K most common tokens of the GPT-Neo tokenizer, evidence that a vocabulary near 10K can work at tiny scale.

The figure below is redrawn after Figure 1 of Sennrich et al. (2016) for the toy dictionary {low, lowest, newer, wider}, alongside this chapter's vocabulary trade. Chapter 13 trains a BPE tokenizer from 256 raw bytes up to 8,192 entries (`data/prepare_tokenizer.py`), then sets `vocab_size = 8192` and `tokenizer_path = "data/tokenizer_8k.json"`. Parameters fall from 14,564,945 to 3,754,240 and throughput rises from 35,963 to 55,136 tokens/s at 0.8636 BPB with 4.113 bytes per token.

**Paper figure:** [open the figure](../diagrams/ch13_vocab_paper.html)
