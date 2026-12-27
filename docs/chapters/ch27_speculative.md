# Chapter 27: Prompt-lookup speculative decoding

**Diagram:** [open the figure](../diagrams/ch27_speculative.html)

**Question:** One forward pass per new token leaves the GPU underused. Can a
cheap guess about the next few tokens let us verify several tokens in one
forward pass without changing the output?

**What changed:** `smalllm/chapters/ch27_speculative/model.py` gives the model
a speculative `generate` (lines 229-273) on the unchanged chapter 04 body.
`_propose_draft` (lines 161-176) looks at the last 3, then 2, then 1 tokens of
the row, finds the longest suffix that occurred earlier in the same row, and
returns the tokens that followed it, up to `DRAFT_TOKENS = 5` (line 123).
`_generate_greedy_row` (lines 178-226) appends the draft to the window and
scores every drafted position in one forward pass: where the argmax matches
the draft the token is kept, the first mismatch is taken instead, and if all
match one bonus token is appended. `last_stats` (line 135) records the counts.

**Why it works:** The draft is only a proposal. The logits at every drafted
position are the real model's predictions for that prefix, so the accepted
tokens are what the naive greedy loop would have picked: the output is
identical and the speedup is lossless (Leviathan et al. 2023). Drafting stops
when the context window is full, and the guarantee holds for greedy decoding
only, so temperature above 0 falls back to plain sampling.

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
The acceptance rate and speedup come from the generation path
(`scripts/bench_generation.py`, `results/inference_bench.json`), not BPB. The
chapter 04 row, from `results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch27_speculative
```

**What to notice:** BPB stays 0.8665 by design, since the output tokens equal
greedy decoding; the gain is forwards saved per token, in `last_stats`.
