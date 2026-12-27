# Chapter 23: The KV cache

**Diagram:** [open the figure](../diagrams/ch23_kv_cache.html)

**Question:** Generation in chapters 04 to 19 is naive: for every new token the
whole window is run through the model again. Which part is repeated?

**What changed:** In `smalllm/chapters/ch23_kv_cache/model.py` attention takes
an optional per-layer `kv_cache` (lines 49-73) and appends the new k and v to
the cached ones. `forward_with_cache` (lines 140-163) runs `idx` at absolute
positions `start_pos .. start_pos + T - 1`, so the position embedding uses the
token's real offset. `generate` (lines 165-210) does one prefill of the
prompt, then one single-token decode step per new token. The causal mask must
be the last T rows of the S x S triangle (line 66), because queries cover only
the newest positions while keys cover the whole cache. No parameters are
added.

**Why it works:** The keys and values of a past token never change once
computed, so recomputing them is wasted work. With a cache each decode step
projects one token and reads the history it already has, so the per-token cost
stops growing with the context and total work per sequence goes from quadratic
in length to linear. This is the attention cache of the original transformer
decoder (Vaswani et al. 2017).

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
The gain is faster generation, measured by the generation path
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
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch23_kv_cache
```

**What to notice:** The table is the 0.8665 baseline because nothing about the
model changed; the training score cannot move. The per-token time of the
cached path comes from the benchmark, which also checks its greedy tokens
match.
