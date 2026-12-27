# Chapter 29: Batched generation

**Diagram:** [open the figure](../diagrams/ch29_batching.html)

## First principles

The model has 14,564,945 parameters and a window of 512 tokens. `generate`
receives `idx` of shape `(B, T0)`: B rows and prompt length T0.
Logits have shape `(B, T, 50257)`; decoding keeps the last position,
`(B, 50257)`, to pick one token per row.

One row at a time means B calls per step, each reading all weights for one
token's matrix-vector product, so weight traffic limits the step, not
arithmetic. Running B rows together reads the weights once and
multiplies them by B vectors: extra rows add arithmetic but almost no weight
reads, so tokens per second rise while a single sequence still waits for one
full pass per step. Rows finish at different times, and a batch tensor cannot shrink mid-loop, so
a finished row needs a rule.

## The idea

The transformer is chapter 04's and `forward` is unchanged. The model owns
`generate` (lines 145-169), which decodes all B rows at once with a boolean
`finished` vector of length B. Each step runs the window, takes the last
logits, and either argmaxes at temperature 0.0 or samples through
`filter_logits` and `torch.multinomial`. When `eos_id` is set, finished rows
have their token overwritten with `eos_id`, and a row finishes on emitting
that id. The loop ends when all rows finish or `max_new_tokens`
is reached.

## Step by step

1. Start with `idx` of shape `(B, T0)` and `finished` of shape `(B,)`, all
   False.
2. Each step, run `idx[:, -context_size:]` and take `logits[:, -1, :]`, shape
   `(B, 50257)`.
3. At temperature 0.0 take `argmax`; otherwise call `filter_logits` and
   `torch.multinomial`, giving `idx_next` of shape `(B, 1)`.
4. If `eos_id` is set, let `done = finished.unsqueeze(1)`, replace `idx_next`
   with `eos_id` where `done` is True, then set
   `finished = finished | (idx_next.squeeze(1) == eos_id)`.
5. Append `idx_next` to `idx` and break if every entry of `finished` is True.

```
finished = zeros(B, bool)
for step in range(max_new_tokens):
    logits = model(idx[:, -context_size:])[:, -1, :]
    next = argmax(logits) if temperature == 0.0 else sample(filter_logits(logits, ...))
    if eos_id is not None:
        next = where(finished, eos_id, next)
        finished = finished or (next == eos_id)
    idx = cat([idx, next], dim=1)
    if eos_id is not None and all(finished): break
```

For B=4 and T0=8, the first step runs `(4, 8, 128)` and returns four next
tokens. If row 2 emits `eos_id` at step 5, its token is frozen to `eos_id`
from step 6 while rows 0, 1 and 3 continue.

## What changed in the code

In `smalllm/chapters/ch29_batching/model.py`, `generate` (lines 145-169) is
the addition; the rest matches chapter 04. The per-row flag is
created at line 147. The sampling branch is at lines 153-157, the finished
handling at lines 159-164, and the loop breaks at lines 167-168. The config
(lines 39-45) is chapter 04's: vocab_size 50257, context_size 512, n_embd 128,
n_head 8, n_layer 8.

## Result

Identical to chapter 04 by design (same model, different generation path), so
there is no chapter JSON: this row is not measured yet. They are measured by
`scripts/bench_generation.py` (`results/inference_bench.json`), not by BPB.
The chapter 04 row, from `results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

This chapter has no training row of its own; 0.8665 is chapter 04's. The
benchmark (CPU, 2 layers, width 64, context 128, random weights, greedy, 100
tokens) uses batch size 1, so it does not exercise multi-row
batching; its 5.9779 ms per token (167.28 tokens/s, matching) measures one
row. A B > 1 throughput gain is not in this file. The gap to the naive loop
(8.0851 ms per token, 123.68 tokens/s) mostly reflects argmax skipping
`filter_logits`.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch29_batching
```

## What to notice

Batching trades per-step work for throughput. A B=4 step does more arithmetic
than B=1, but four sequences share one read of the 14,564,945 weights.
Measure tokens per second and time per sequence separately; the benchmark is
one sequence.

The finished flag fixes a finished row's prefix, not its length. It still
occupies a slot every pass and gets another `eos_id` each step. Shapes stay
static; production systems compact finished rows.

The loop has no KV cache and no padding. Every step recomputes the full window
for every row, and rows need the same prompt length.
Pairing batching with the chapter 23 cache is where serving gets most of its
tokens per second.

## Paper

Yu et al. (2022), "Orca: A Distributed Serving System for Transformer-Based
Generative Models", OSDI 2022,
https://www.usenix.org/conference/osdi22/presentation/yu, introduces
iteration-level scheduling: the scheduler chooses which requests run in each
iteration, so finished requests leave the batch and new requests can join
without waiting for the whole batch. The paper illustrates the extra
computation imposed when a batch keeps running requests that finished earlier.
Kwon et al. (2023), "Efficient Memory Management for Large Language Model
Serving with PagedAttention", https://arxiv.org/abs/2309.06180, studies
batching and KV cache memory in LLM serving, notes that fragmentation and
redundant duplication limit batch size, and reports 2-4x throughput gains from
vLLM over prior systems. This chapter keeps a fixed batch tensor instead of
removing a finished row: the finished mask overwrites that row's token with
eos_id so the tensor is never re-padded and shapes stay static. The benchmark
in `results/inference_bench.json` runs batch size 1 only (5.9779 ms per token,
167.28 tokens/s), so it does not measure a B > 1 throughput gain.

**Paper figure:** [open the figure](../diagrams/ch29_batching_paper.html)

Drawn from the iteration-level scheduling method in Yu et al. (2022), the
figure shows a batch of four rows at step 5, where row 2 emits EOS, and at
step 6, where the finished mask overwrites that row's token with eos_id while
rows 0, 1 and 3 keep sampling. It maps to the `finished` vector in `generate`:
every row advances through one shared forward pass, no row is re-padded, and
batched greedy output equals per-row generation.

