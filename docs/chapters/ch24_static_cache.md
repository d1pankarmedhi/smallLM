# Chapter 24: A static preallocated cache

**Diagram:** [open the figure](../diagrams/ch24_static_cache.html)

**Question:** The chapter 23 cache grows with `torch.cat` on every decode
step, so each step allocates a new tensor and copies the whole history in.
What does that cost?

**What changed:** Same model and weights as chapter 23; only the cache layout
differs, in `smalllm/chapters/ch24_static_cache/model.py`. `generate` (lines
171-228) allocates one fixed buffer per layer, shaped (B, n_head,
context_size, head_dim), and each step writes the new k and v in place at
`pos` with a slice assignment (lines 95-99). `attention_from_cache` (lines
67-81) treats the first `length = pos + T` slots as valid and fills every slot
at or past `length` with -inf before the softmax.

**Why it works:** Two wins. First, the buffer never moves or reallocates: one
slice store per layer replaces an allocation plus a full copy. Second, the
buffer size is `context_size` however many tokens have been generated, so
every decode step runs on identical shapes, which CUDA graph capture needs
later. `inference_mode` drops the autograd view and version bookkeeping on the
buffers. When the buffer is full, the last `context_size` tokens are
re-prefilled and the position resets.

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
The gain is speed, measured by the generation path
(`scripts/bench_generation.py`, `results/inference_bench.json`), not by BPB.
The chapter 04 row, from `results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch24_static_cache
```

**What to notice:** The 0.8665 row is chapter 04's: preallocating the cache
cannot change what the model predicts, only how fast it says it, so read the
per-token time of the benchmark.
