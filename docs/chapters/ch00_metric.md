# Chapter 00: The instrument

**Diagram:** [open the figure](../diagrams/ch00_metric.html)

**Question:** Before any model: what exactly are we measuring, and what does a
trivial guess score?

**What changed:** Nothing yet. This chapter is the measuring tool itself, in
`smalllm/chapters/ch00_metric/run.py`. `unigram_nats` (lines 27-31) scores a
frequency-only model with Laplace smoothing, `uniform_bpb` at line 48 scores a
model that guesses evenly over the 50,257 token vocabulary, and the script
writes `results/ch00_metric_seed1337.json` at line 84. Nothing is trained.

**Why it works:** Loss is measured per token, but tokens are not the same
size. A byte is the same unit for every tokenizer, so bits per byte (BPB)
divides nats per token by the average bytes per token and makes different
tokenizers comparable. The script prints two reference points: uniform BPB
(guess evenly) and unigram BPB (guess by token frequency). Every later chapter
has to beat the unigram number. This is the cross-entropy view of a language
model that Shannon (1948) introduced.

**Result:**

| Field | Value |
|---|---|
| Params | 0 |
| Val BPB (unigram) | 2.0799 |
| Uniform BPB | 3.837 |
| Bytes per token | 4.0701 |
| Device | cpu |

**Run it:**

```sh
python -m smalllm.chapters.ch00_metric.run --corpus data/tinystories_valid.txt
```

**What to notice:** No model is trained here. 2.0799 BPB is what a plain
frequency table scores, and it is the bar the neural models start from on
their way to 0.8665 in chapter 04.
