# Chapter 15: The modern tiny stack

**Diagram:** [open the figure](../diagrams/ch15_modern.html)

**Question:** Chapters 05 to 11 each measured one change against the chapter
04 baseline. Do the winners still win when they are stacked into one model?

**What changed:** `smalllm/chapters/ch15_modern/model.py` is chapter 04 with
six changes at once, the LLaMA-style tiny model: tied embedding and head
(lines 191-207), RMSNorm instead of LayerNorm (lines 78-93),
`F.scaled_dot_product_attention` with `is_causal=True` (lines 96-162), SwiGLU
with the parameter-matched width helper `swiglu_hidden` (lines 41-45 and
164-175), RoPE tables (lines 47-66), and grouped-query attention with
`n_kv_head = 2` (lines 73 and 108-109).

**Why it works:** Every piece already had its own chapter. Tying frees the
vocabulary parameters, RMSNorm and pre-norm blocks keep the residual stream
well scaled, SDPA fuses the attention math, SwiGLU gates the feed-forward
network at the same parameter count, RoPE encodes position as rotation, and
GQA shrinks the key and value projections by the query-to-KV head ratio.
Nothing new is added on top, so the delta against chapter 04 is the sum of
chapters 05, 06, 07, 08, 09 and 11.

**Result:**

| Field | Value |
|---|---|
| Params | 7820544 |
| Val BPB | 0.7926 |
| Uniform BPB | 3.837 |
| Wall time (s) | 327.8 |
| Train tokens/s | 60996.7 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch15_modern
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch15_modern --seed 1 --device cuda`.

**What to notice:** 0.7926 is 0.0739 below the 0.8665 baseline with 7820544
parameters against 14564945 and 327.8 s against 556.0 s. Only Muon (0.7679)
has measured lower so far, and that run keeps the full 14.56M baseline model.
