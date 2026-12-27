# Chapter 00: The instrument

**Diagram:** [open the figure](../diagrams/ch00_metric.html)

**Question:** Before any model: what exactly are we measuring, and what does a
trivial guess score?

## First principles

A language model assigns a probability to the next token given the tokens
before it. A token is one integer id from the fixed vocabulary; this project
uses the GPT-2 byte-pair tokenizer, which has 50,257 tokens. On
`data/tinystories_valid.txt` it produces 5,256,022 training tokens and 276,632
held-out validation tokens. The validation slice decodes to 1,125,927 UTF-8
bytes, so one token carries 4.0701 bytes on average.

A model's loss on a token is its negative log probability, measured in nats:
`-ln p(correct token)`. Nats per token are not comparable across tokenizers,
because longer tokens pack more text into each token and need fewer
predictions per sentence. Bits per byte (BPB) fixes that. It converts nats to
bits with `ln 2` and divides by bytes per token:

    bpb = (nats_per_token / ln 2) / bytes_per_token

Raw loss per token fails when the tokenizer changes; BPB is the same unit for
every tokenizer. The simplest reference guesses every token with probability
`1 / 50,257`. Shannon (1948) framed prediction quality as cross-entropy, and
this chapter builds that view before any neural network exists.

## The idea

Measure held-out quality in bits per byte. Calibrate the scale with two models
that ignore context: uniform guessing and a unigram frequency table. The
uniform model sets the score of a model with no data; the unigram model is
the data-driven floor every later chapter must beat. Nothing is trained.

## Step by step

1. Tokenize the corpus with the GPT-2 tokenizer (`vocab_size = 50257`) and
   hold out the last 5 percent as a contiguous validation slice. That leaves
   5,256,022 training tokens and 276,632 validation tokens, or 1,125,927
   bytes, which gives 4.0701 bytes per token.
2. Score uniform guessing. Every token gets probability `1 / 50257`, so the
   cost per token is `ln(50257)` nats. Divide by `ln 2` and by 4.0701 to get
   3.837 BPB.
3. Score the unigram model. Count each token in the training split, add one
   to every count, and divide by the total plus 50,257. This Laplace
   smoothing keeps unseen tokens at a small positive probability. Evaluate
   `-ln p(validation token)` on the validation slice: 5.86794 nats per token,
   or 2.0799 BPB.
4. Write the result JSON with both baselines.

    counts = bincount(train_tokens, minlength=vocab_size)
    probs = (counts + 1) / (counts.sum() + vocab_size)
    nats = mean(-log(probs[val_tokens]))
    bpb = (nats / ln 2) / bytes_per_token

## What changed in the code

This is a script-only chapter. `smalllm/chapters/ch00_metric/run.py` defines
`unigram_nats` at lines 27-31, computes the unigram BPB at line 47, and
calls `uniform_bpb` at line 48 (the function lives in
`smalllm/core/metrics.py`); the result is written at line 84. Config defaults
come from `TrainConfig`: `val_frac = 0.05`. There is no model, no optimizer,
and no training loop.

## Result

| Field | Value |
|---|---|
| Params | 0 |
| Val BPB (unigram) | 2.0799 |
| Uniform BPB | 3.837 |
| Bytes per token | 4.0701 |
| Device | cpu |

The unigram baseline is 2.0799 BPB, 1.7571 below the uniform 3.837, so token
frequency already carries information. Chapter 04's transformer reaches
0.8665 BPB, 1.2134 below the unigram floor. Both numbers depend on the split
and corpus: change either and the baselines move, so compare runs only on
this held-out slice.

## Run it

```sh
python -m smalllm.chapters.ch00_metric.run --corpus data/tinystories_valid.txt
```

## What to notice

No model is trained here. 2.0799 BPB comes from counting token frequencies in
the training split, and it is the bar every neural model starts from on its
way to 0.8665 in chapter 04.

Loss per token is the wrong unit for comparing tokenizers. Chapter 13 trains
an 8k BPE tokenizer on the same corpus; its token count and nats per token
will differ from GPT-2's 50,257-token vocabulary. BPB divides out token size,
so both fit one scale.

The 4.0701 bytes per token is high because BPE merges common words into
single ids. That changes the divisor converting per-token loss to per-byte
loss, not the BPB comparison itself. The validation slice is contiguous, so
it tests the tail of the corpus.

## Check yourself

1. Why report bits per byte instead of loss per token?
2. A model assigns probability `1 / 50,257` to each token on text with 4.0701
   bytes per token. What is its BPB?
3. What does the unigram model do that the uniform model does not?

**Answers.** BPB converts per-token loss into a per-byte unit, so models with
different tokenizers can be compared on the same held-out text. The uniform
model's BPB is `(ln 50257 / ln 2) / 4.0701 = 3.837`, the value printed by the
script. The unigram model reads token frequencies from the training split and
gives common tokens higher probability; Laplace smoothing keeps rare or
unseen tokens above zero.
