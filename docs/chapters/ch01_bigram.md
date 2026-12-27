# Chapter 01: Counting bigrams

**Diagram:** [open the figure](../diagrams/ch01_bigram.html)

**Question:** What is the simplest model that learns anything from data at
all?

**What changed:** The first learned model, in
`smalllm/chapters/ch01_bigram/run.py`. `BigramModel` (lines 33-72) counts
every adjacent token pair in the training split. `fit` (line 40) builds the
count table and `log_prob` (line 55) turns counts into a probability with the
backoff at line 63:

    p(next | prev) = (count(prev, next) + alpha * p_unigram(next)) / (count(prev) + alpha)

There are no gradients and no optimizer.

**Why it works:** Counting pairs is maximum likelihood for a bigram model,
the classical n-gram idea from Shannon (1948). A pair never seen in training
would get probability zero and an infinite loss, so each row backs off to the
unigram distribution with weight alpha = 1.0. The model sees one token of
history, which is why it is cheap, and why it cannot capture grammar or story
structure.

**Result:**

| Field | Value |
|---|---|
| Params | 268268 |
| Val BPB | 1.3245 |
| Uniform BPB | 3.837 |
| Bytes per token | 4.0701 |
| Wall time (s) | 6.7 |
| Device | cpu |

**Run it:**

```sh
python -m smalllm.chapters.ch01_bigram.run --corpus data/tinystories_valid.txt
```

**What to notice:** 1.3245 BPB is far below the 2.0799 unigram floor, so
learning from data helps. It is still 0.4580 above chapter 04's 0.8665,
because one token of context is all it gets.
