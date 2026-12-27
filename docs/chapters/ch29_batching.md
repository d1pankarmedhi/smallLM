# Chapter 29: Batched generation

**Diagram:** [open the figure](../diagrams/ch29_batching.html)

**Question:** Generating one sequence at a time leaves most of the GPU idle.
What happens to latency and throughput when B rows decode together, and what
do you do when rows finish early?

**What changed:** `smalllm/chapters/ch29_batching/model.py` adds a `generate`
method to the unchanged chapter 04 model (lines 145-169) that decodes a batch
of B rows at once with a per-row finished flag. Each step runs the whole
window, takes the last logits and samples or argmaxes one token per row. When
a row emits the end token, `finished` marks it and later steps re-append the
end token to that row (lines 159-164), so its prefix stays fixed while the
rest keep decoding. The loop stops when every row has finished or
`max_new_tokens` hits.

**Why it works:** A single decode step is limited by reading the weights out
of memory, not by arithmetic: each weight is used a handful of times per
token. Running B rows through the model reads the weights once and reuses them
B times, so extra rows cost almost no extra weight traffic. Batching makes no
single sequence finish sooner; it raises throughput, sequences per second, by
keeping the GPU busy instead of sitting in the weight-read gap.

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
They are measured by `scripts/bench_generation.py`
(`results/inference_bench.json`), not by BPB. The chapter 04 row, from
`results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch29_batching
```

**What to notice:** The BPB row is the 0.8665 baseline because the model is
unchanged; batching is an inference-time choice. The measured difference is
per-sequence latency against tokens per second, and the per-row EOS handling
stops a short row from running on to `max_new_tokens`.
