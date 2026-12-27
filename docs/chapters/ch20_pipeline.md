# Chapter 20: The input pipeline

**Diagram:** [open the figure](../diagrams/ch20_pipeline.html)

**Question:** The model only sees batches of token windows. Where do those
windows come from, and what does the cheapest way to produce them look like?

**What changed:** Nothing in the model. This chapter compares three ways to feed
the same tokens to the same `Batcher` interface, measured in
`smalllm/chapters/ch20_pipeline/run.py`:

1. the old approach: build every sliding window (stride 1, context 256) as a
   tensor and keep them in Python lists, the way the original `TextDataset`
   did;
2. the harness `Batcher`: keep one flat token tensor and slice random windows
   on the fly in `next()`;
3. a `DataLoader` over a `TensorDataset` of materialized windows, with
   `num_workers` 0, 2 and 4.

**Why it works:** A window is a view, not a copy. Slicing one tensor with
`tokens[starts[:, None] + offsets]` costs a few microseconds and a batch of
memory. Materializing 199,744 windows as separate tensors costs seconds of
startup and a gigabyte of RAM for the same data. Workers help only when there
is real per-sample CPU work (tokenization, augmentation); when the per-sample
work is an array index, process spawn and queue overhead dominate, especially
on Windows where workers start with `spawn`.

**Result** (measured on TinyStories, `results/ch20_pipeline_seed1337.json`,
CPU, slice of 200,000 tokens, context 256, stride 1):

| Approach | Setup (s) | Memory (MB) | Batches/s |
|---|---|---|---|
| Python list of windows (old) | 10.78 | 1068.2 | n/a |
| Batcher, slice on the fly | 0.00 | 0.3 | 7844.1 |

| DataLoader workers | Batches | Seconds | Batches/s |
|---|---|---|---|
| 0 | 64 | 0.026 | 2506.4 |
| 2 | 64 | 2.959 | 21.6 |
| 4 | 64 | 3.964 | 16.1 |

**Run it:**

```sh
python -m smalllm.chapters.ch20_pipeline.run --corpus data/tinystories_valid.txt
```

**What to notice:** The on-the-fly batcher needs 0.0 s of startup against 10.78 s, and 0.3 MB
against 1068.2 MB of memory. Adding DataLoader workers
made throughput about 100x worse here, because there is nothing for a process
to do that a slice does not already do faster. The lesson is to measure the
pipeline before parallelizing it.
