# Chapter 01: Counting bigrams

**Diagram:** [open the figure](../diagrams/ch01_bigram.html)

## First principles

A token is one integer id from the 50,257-token GPT-2 vocabulary. A language
model turns a sequence of ids into a probability for the next id. Chapter 00
left us with a unigram table: it scores each token by its own frequency and,
at 2.0799 BPB, ignores what came before. The next question is whether the
previous token helps.

A bigram model conditions on exactly one previous token: `p(next | prev)`.
For each previous token it keeps a row of counts over the tokens that
followed it in the training split. There are 5,256,022 training tokens and
268,268 distinct `(prev, next)` pairs, so the stored table has 268,268
entries. The result table reports that count under Params; no gradients are
involved.

Raw counting fails on held-out text: an unseen pair gets probability zero
and `-ln 0` is infinite, so one unseen pair makes the average validation loss
infinite. The fix is backoff to the unigram distribution with smoothing
weight `alpha = 1.0`:

    p(next | prev) = (count(prev, next) + alpha * p_unigram(next))
                     / (count(prev) + alpha)

## The idea

Count every adjacent pair in the training split, then smooth each row toward
the unigram frequency of the next token. This is maximum likelihood for a
bigram model with a backoff prior, the classical n-gram idea from Shannon
(1948). There are no gradients, no optimizer, and no neural network; the
model learns from data and sets the bar the neural chapters must clear.

## Step by step

1. Tokenize the corpus and split it as in chapter 00: 5,256,022 training
   tokens and 276,632 validation tokens.
2. `fit` builds the unigram distribution first, with `+1` smoothing over all
   50,257 tokens. Then it walks the training ids in adjacent pairs and
   increments `rows[prev][next]`. The walk produces 268,268 distinct pairs.
3. `log_prob` handles a new context: if `prev` has no row, return
   `log(p_unigram(next))`. Otherwise it uses the formula above with
   `alpha = 1.0`, where `total` is the row sum.
4. `evaluate_nats` averages `-log_prob(prev, next)` over the first 200,000
   validation tokens (line 106), then converts nats per token to BPB with
   4.0701 bytes per token.
5. For a sample, start from the prompt "Once upon a time" (4 token ids) and
   draw 80 new tokens from the backoff distribution for the last token.

    for i in range(len(train_tokens) - 1):
        rows[train_tokens[i]][train_tokens[i + 1]] += 1
    p = (count(prev, next) + alpha * p_unigram(next)) / (row_total + alpha)

## What changed in the code

This is the first learned model and still a script:
`smalllm/chapters/ch01_bigram/run.py`. `BigramModel` starts at line 33;
`fit` starts at line 40 and builds the count table; `log_prob` is at line 55
and applies the backoff formula at line 63. `evaluate_nats` is at line 67 and
`sample` at line 74. The smoothing weight defaults to `alpha = 1.0` at line
96. There is no gradient step anywhere.

## Result

| Field | Value |
|---|---|
| Params | 268268 |
| Val BPB | 1.3245 |
| Uniform BPB | 3.837 |
| Bytes per token | 4.0701 |
| Wall time (s) | 6.7 |
| Device | cpu |

1.3245 BPB is 0.7554 below the unigram floor of 2.0799, so the previous
token does carry usable information. It is still 0.4580 above chapter 04's
0.8665, because one token of history cannot see grammar or story structure.
The count is deterministic for a fixed split and alpha, so there is no seed
noise; changing either changes the number, so compare at the same alpha and
split.

## Run it

```sh
python -m smalllm.chapters.ch01_bigram.run --corpus data/tinystories_valid.txt
```

## What to notice

The 268,268 "Params" in the table are stored pair counts, not learned
weights. A model can be a real baseline without a single gradient step, and
fitting it takes 6.7 seconds on CPU against 556 seconds for chapter 04 on a
Tesla T4.

Backoff keeps the validation loss finite. With `alpha = 0`, a single unseen
pair gets probability zero and the average loss becomes infinite. At
`alpha = 1.0`, frequent previous tokens follow their counts closely; a rare
or unseen previous token leans on the unigram probabilities.

The limit is the one-token history. A bigram can learn common word pairs, but
it cannot use the subject from ten tokens back. Chapter 02 widens the window
to 64 tokens with an MLP, chapter 03 makes the window content-based with
attention, and chapter 04 reaches 0.8665.

## Paper

Shannon (1948), "A Mathematical Theory of Communication", Bell System
Technical Journal 27(3), 379-423,
https://doi.org/10.1002/j.1538-7305.1948.tb01338.x. The paper describes n-gram
approximations to English, where each next symbol is scored from the symbols
before it and digram probabilities give the second-order approximation, the
bigram model used here.

Jurafsky and Martin, "Speech and Language Processing" (3rd ed. draft, 2026),
chapter 3, "N-gram Language Models",
https://web.stanford.edu/~jurafsky/slp3/3.pdf. The chapter covers bigram
probabilities from counts, smoothing unseen pairs, and interpolation or
backoff to lower-order distributions, which is the `alpha = 1.0` backoff row
used here.

**Paper figure:** [open the figure](../diagrams/ch01_bigram_paper.html)

The figure shows the bigram table as 50,257 rows `P(next | prev)` with each
row normalized, and one worked row for prev `' the'` (id 262): 200,385 counts
and 2,918 non-zero next tokens, where `park` (count 8,049) gets 0.0402 and a
zero-count `' the'` gets 1.88e-07 through the unigram prior. The measured
score for the table is 1.3245 BPB.
