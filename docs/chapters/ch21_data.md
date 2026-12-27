# Chapter 21: Data size and duplication

**Diagram:** [open the figure](../diagrams/ch21_data.html)

## First principles

A token is one vocabulary item; `vocab_size` is 50257 and the corpus averages
4.0701 bytes per token. Bits per byte (BPB) is cross entropy in bits divided
by the original text bytes, so lower is better; the uniform baseline is 3.837.
One nat is `1 / ln(2) = 1.4427` bits, and `BPB = nats_per_token / (ln(2) *
4.0701)`.

Two counting models stand in. The unigram (chapter 00) ignores order and uses
Laplace-smoothed frequency, `(count + 1) / (total + vocab_size)`. The smoothed
bigram (chapter 01) estimates the next token from the previous one with
backoff to the unigram: `(count(prev, next) + alpha * p_unigram(next)) /
(count(prev) + alpha)`, with alpha = 1.0. Neither uses gradients. One epoch is
one pass over the training pool; effective epochs is fraction times repeats.

The obvious assumption is that more tokens always help and duplication is free
extra data. Counting shows why that fails: repeating pairs multiplies counts
without adding contexts.

## The idea

Train both counting models on 10%, 25%, 50% and 100% of a 500000-token pool,
and on exact 2x and 4x copies of the full pool. Score every model on the same
held-out slice in BPB. With no gradients, any difference comes only from token
statistics, isolating how data size helps and whether repetition acts like new
data.

## Step by step

1. Tokenize TinyStories and split 95/5: 5256022 training tokens, 276632
   validation tokens, 4.0701 bytes per token.
2. Pool = first 500000 training tokens; validation slice = first 50000
   validation tokens.
3. Fractions: `pool[:int(500000 * fraction)]` gives 50000, 125000, 250000 and
   500000 tokens, one copy each.
4. Repeats: `pool[:500000].repeat(2)` and `.repeat(4)` give 1000000 and
   2000000 tokens. Effective epochs are 0.10, 0.25, 0.50, 1.00, 2.00 and
   4.00.
5. The unigram counts, smooths, averages `-log p` on the validation tokens and
   converts nats to BPB. The bigram counts adjacent pairs from `train_tokens`
   and scores validation pairs with the backoff formula.
6. All rows use the same 50000 held-out tokens.

```text
pool = corpus.train[:500000]
val = corpus.val[:50000]
for fraction in (0.10, 0.25, 0.50, 1.00):
    score(pool[:int(500000 * fraction)])
for repeats in (2, 4):
    score(pool.repeat(repeats))
```

## What changed in the code

No model code. In `smalllm/chapters/ch21_data/run.py`, `FRACTIONS` (line 43)
and `DUP_REPEATS` (line 44) define the grid. `run_row` (line 47) slices or
repeats the pool, calls `unigram_nats` from
`smalllm/chapters/ch00_metric/run.py` and `BigramModel(alpha=alpha).fit(
train_tokens)` from `smalllm/chapters/ch01_bigram/run.py`, and converts nats
with `bpb_from_nats`. `main` (line 70) sets the defaults `--max-train-tokens
500000`, `--val-tokens 50000` and `--alpha 1.0`.

## Result

(measured on TinyStories, `results/ch21_data_seed1337.json`, held-out slice of
50,000 tokens from the 276,632-token validation split, bytes per token 4.0701)

| Fraction | Repeats | Effective epochs | Train tokens | Unigram BPB | Bigram BPB |
|---|---|---|---|---|---|
| 0.10 | 1 | 0.10 | 50,000 | 2.3148 | 1.8038 |
| 0.25 | 1 | 0.25 | 125,000 | 2.1987 | 1.6449 |
| 0.50 | 1 | 0.50 | 250,000 | 2.1461 | 1.5452 |
| 1.00 | 1 | 1.00 | 500,000 | 2.1180 | 1.4783 |
| 1.00 | 2 | 2.00 | 1,000,000 | 2.1053 | 1.5011 |
| 1.00 | 4 | 4.00 | 2,000,000 | 2.0996 | 1.5252 |

From 10% to 100% at one copy each, bigram BPB falls 1.8038 -> 1.4783 (0.3255)
and unigram BPB falls 2.3148 -> 2.1180 (0.1968); the bigram gains more because
pair contexts improve only when seen. Duplication reverses the bigram: 2x gives
1.5011 and 4x gives 1.5252, worse than 1.4783, while the unigram edges down to
2.1053 and 2.0996. Repeating adds no new pairs, and alpha = 1.0 becomes small
next to doubled or quadrupled counts, so the bigram trusts observed pairs more
and pays on unseen held-out pairs. These are counting models, not the 14.6M
transformer; the computation has no randomness. What would change the
reader's mind: distinct tokens past 500000 still improving BPB, or a
gradient-trained model showing the same overconfidence under duplication.

## Run it

```sh
python -m smalllm.chapters.ch21_data.run --corpus data/tinystories_valid.txt
```

## What to notice

BPB is tokenizer-independent. At 100% the unigram's 2.1180 BPB times
`ln(2) * 4.0701` is 5.975 nats per token, matching `unigram_nats` 5.97538 in
the JSON.

A row can show more tokens without more distinct ones: the 4x row repeats the
same 500000 unique tokens, so its effective epochs are 1.00 * 4 = 4.00.

No optimizer or architecture is involved, yet data size moves bigram BPB by
0.3255. The bigram at 500000 tokens is still far above the transformer's
0.8665; the point is the direction of the data effect, not a model comparison.
In larger models, repeating data is normal when new text runs out; this is a
miniature warning that repeat counts raise confidence in seen pairs without
adding contexts. The docstring notes the transformer version: truncate the
corpus, make 2x and 4x copies, and run the shared harness once per file.

## Paper

Kaplan et al. (2020), "Scaling Laws for Neural Language Models",
https://arxiv.org/abs/2001.08361, fit power laws for cross-entropy loss against
model size, dataset size and compute, and report that width and depth matter
little within a wide range while larger models are more sample-efficient.
Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models",
https://arxiv.org/abs/2203.15556, train over 400 models from 70 million to 16
billion parameters and conclude that model size and training tokens should be
scaled equally; their Chinchilla model uses 70B parameters and 4x more data
than Gopher. Muennighoff et al. (2023), "Scaling Data-Constrained Language
Models", https://arxiv.org/abs/2305.16264, report that under a fixed compute
budget, training with up to 4 epochs of repeated data gives negligible loss
change compared with unique data, while further repetition eventually reduces
the value of extra compute to zero.

**Paper figure:** [open the figure](../diagrams/ch21_data_paper.html)

Muennighoff et al. (2023) plot loss on repeated data in Figure 1; this figure
applies the same loss-versus-effective-epochs view to the chapter's two
counting models, using the values in the Result table and
`results/ch21_data_seed1337.json`. The unique-data curve falls from 1.8038 to 1.4783
bigram BPB, the 2x and 4x copies of the same 500,000 tokens rise to 1.5011 and
1.5252 in the shaded region, and the rows come from `run_row` in
`smalllm/chapters/ch21_data/run.py`.
