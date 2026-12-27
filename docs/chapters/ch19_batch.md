# Chapter 19: Batch size and gradient accumulation

**Diagram:** [open the figure](../diagrams/ch19_batch.html)

**Question:** A larger batch is often wanted for stability, but memory decides
how many rows fit in one forward pass. How do you get a big batch on a small
GPU, and what does it cost in quality if the learning rate is not adjusted?

**What changed:** Same model code as chapter 04. One Config default in
`smalllm/chapters/ch19_batch/model.py`: `grad_accum = 4` (line 31). Every
optimizer step averages gradients over 4 micro-batches of 16, an effective
batch of 64, on the same 20M token budget. Fewer, larger steps: 610 optimizer
steps instead of 2441.

**Why it works:** Gradients are linear in the batch, so averaging four
micro-batch gradients is mathematically the same as one batch four times
larger (up to rounding). The harness divides the loss by `grad_accum` before
backward and steps the optimizer once per group of four, so the optimizer sees
the same update direction it would see from a real batch of 64, while each
micro-batch still needs only the memory of 16 rows. Batch size is a memory
decision before it is a quality decision.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 1.0596 |
| Uniform BPB | 3.837 |
| Wall time (s) | 544.1 |
| Train tokens/s | 36737.4 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch19_batch
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch19_batch --seed 1 --device cuda`.

**What to notice:** 1.0596 is 0.1931 worse than the 0.8665 baseline. With the
learning rate left at 0.001 for a batch 4x larger, the run takes a quarter of
the steps it needs in the same token budget, so it is under-trained rather
than damaged. Peak memory was 7043.1 MB against the baseline 6987.6 MB,
because accumulation does not shrink the micro-batch of 16.
