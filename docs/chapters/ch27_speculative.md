# Chapter 27: Prompt-lookup speculative decoding

**Diagram:** [open the figure](../diagrams/ch27_speculative.html)

## First principles

Generation is autoregressive. For one row, the model reads up to 512 token
ids, shape `(1, T)`, and returns logits `(1, T, 50257)`. Greedy decoding
appends the argmax of the last row; the next token needs another full pass. Each pass reads all 14,564,945 weights for one
step, so decoding is often memory-bound.

A cheap guess is to reuse text: if the last few tokens appeared earlier in
the same row, what followed that occurrence is a plausible continuation. A
guess is only a proposal; accepting one without checking could change the
output.

## The idea

The body and weights are chapter 04's. `generate` adds prompt-lookup
speculative decoding (Leviathan et al. 2023). `_propose_draft`
tries the last 3, 2, then 1 tokens, finds the longest suffix that occurred
earlier, and returns up to `DRAFT_TOKENS = 5` tokens that followed.
`_generate_greedy_row` appends the draft and runs one forward pass. It
compares the model's argmax with each draft token: matches are kept, the
first mismatch is replaced by the argmax and ends the draft. If all match, a
bonus token is appended. The output equals greedy decoding. Temperature above
0 falls back to plain sampling.

## Step by step

Take row `A B C D A B` in a window with room. Suffix `D A B` has no earlier
match; `A B` occurs at the start followed by `C D`, so the draft is `C D`.

1. `max_draft = min(DRAFT_TOKENS, remaining, context_size - len(tokens))`.
2. `_propose_draft` tries suffix lengths `(3, 2, 1)`, scanning backward for
   the most recent earlier match (overlap allowed), returning up to
   `max_draft` tokens after.
3. Run one forward on `tokens + draft`, counting one forward in `last_stats`.
4. With `base = len(input_tokens) - len(draft) - 1`, at draft position j
   compare `argmax(logits[0, base + j])` with `draft[j]`; keep matches, and at
   the first mismatch keep the argmax and stop.
5. If all drafted tokens matched, append
   `argmax(logits[0, base + len(draft)])`.
6. Append accepted tokens up to `remaining`; stop a row on `eos_id` and pad
   unequal rows with `eos_id`, or 0.

```
draft = _propose_draft(tokens, max_draft)
logits = model(tokens + draft)
base = len(input_tokens) - len(draft) - 1
for j, token in enumerate(draft):
    pred = argmax(logits[base + j])
    if pred == token: keep token
    else: keep pred; stop
if every draft token matched:
    keep argmax(logits[base + len(draft)])
```

## What changed in the code

In `smalllm/chapters/ch27_speculative/model.py`, the model classes and
`forward` are chapter 04's. `DRAFT_TOKENS = 5` and `SUFFIX_LENGTHS = (3, 2, 1)`
are class constants at lines 123-124. `self.last_stats` at line 135 counts
`proposed`, `accepted` and `forwards` for the last call. `_propose_draft` is
at lines 161-176, `_generate_greedy_row` at lines 178-226, and `generate` at
lines 229-273. `generate` also accepts temperature, top_k and top_p; above
0 it runs plain sampling.

## Result

Identical to chapter 04 by design (same model, different generation path), so
there is no chapter JSON: this row is not measured yet. The acceptance rate
and speedup come from the generation path (`scripts/bench_generation.py`,
`results/inference_bench.json`), not BPB. The chapter 04 row, from
`results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

This chapter has no training row of its own; 0.8665 is chapter 04's. On CPU
(2 layers, width 64, context 128, random seed 1337 weights, batch 1, greedy,
100 tokens) it records 5.9807 ms per token (167.21
tokens/s) against 8.0851 ms per token (123.68 tokens/s) for the naive loop,
with matching tokens. Counts come from `last_stats`. That is slower than chapter
25's 4.7404 ms and chapter 23's 4.4249 ms, which remove per-token work.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch27_speculative
```

## What to notice

The draft never affects the output: the model sees the real prefix plus the
draft, so its logits at each drafted position are true predictions for that
prefix. Keeping matches and taking the argmax at the first mismatch
reproduces greedy decoding token for token. Drafting happens only while the
window has room, and the guarantee is greedy only: above temperature 0
`generate` runs plain sampling, since one sampled draft does not preserve it.

The lookup is free and works best on repetitive text; the random-weight
benchmark repeats enough to beat the naive loop, not a guarantee for natural
text.

## Paper

Leviathan, Kalman and Matias (2023), "Fast Inference from Transformers via
Speculative Decoding", https://arxiv.org/abs/2211.17192, introduces
speculative decoding: a cheaper approximation model proposes several tokens,
the target model scores them in one parallel pass, and a sampling correction
keeps the output distribution unchanged. It reports 2x-3x speedups on T5-XXL
with identical outputs, and illustrates accepted, rejected and corrected
tokens across iterations. Chen et al. (2023), "Accelerating Large Language
Model Decoding with Speculative Sampling", https://arxiv.org/abs/2302.01318,
presents speculative
sampling with a draft model and modified rejection sampling, reporting 2-2.5x
speedups on 70B-parameter Chinchilla. Saxena (2023), "Prompt Lookup Decoding",
https://github.com/apoorvumang/prompt-lookup-decoding, replaces the draft model
with n-gram string matching in the prompt: the training-free drafter used
here.

**Paper figure:** [open the figure](../diagrams/ch27_speculative_paper.html)

Drawn from the verify step in Leviathan et al. (2023) with the prompt-lookup
drafter of Saxena (2023), the figure shows the chapter's version of that step:
a suffix match on the context proposes up to 5 tokens, one target forward runs
over context plus
draft, and the loop compares each drafted position's argmax with the proposal.
Matches are kept, the first mismatch is replaced by the target argmax and ends
the draft, and a bonus token is appended if every draft token matched. The
chapter guarantees lossless output for greedy decoding only and falls back to
plain sampling above temperature 0, unlike the rejection-sampling correction
in the two papers. Its measured CPU rate is 167.21 tokens/s against 123.68
tokens/s for the naive loop.

