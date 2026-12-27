# Chapter 20: The input pipeline

**Diagram:** [open the figure](../diagrams/ch20_pipeline.html)

## First principles

The model reads batches of token ids, not text. A token is a vocabulary index;
the tokenizer (`vocab_size` 50257) turns TinyStories into one flat tensor. The
training split has 5256022 tokens and validation has 276632; this experiment
uses the first 200000 training tokens.

A window is one training example: `x = tokens[i : i + 256]`,
`y = tokens[i + 1 : i + 257]`. The model sees 256 positions
(`context_size = 256`) and predicts the next token at each, so `y` is `x`
shifted by one. With stride 1 there are 200000 - 256 = 199744 windows, all
views into the same array; one token appears in up to 256 windows. The old
`TextDataset` pattern builds all 199744 windows as tensors in two Python lists,
creating 399488 tensor objects for data already in one array. Adding
`DataLoader` workers also fails here: slicing is cheap, and there is no
per-sample CPU work to parallelize.

## The idea

Keep one flat tensor and slice batches on demand. `Batcher.next` draws 32
random starts, adds `arange(256)` to form an index grid of shape (32, 256), and
gathers `tokens[idx]` and `tokens[idx + 1]`. The script compares that with a
`DataLoader` over a `TensorDataset` at `num_workers` 0, 2 and 4. Workers pay
off when `__getitem__` does real CPU work such as tokenization, decoding or
augmentation; on a `TensorDataset` each item is a tuple lookup, so process
spawn and queues dominate, especially on Windows where each worker imports
torch again.

## Step by step

1. Tokenize TinyStories, split 95/5, and take `corpus.train[:200000]`.
2. `materialize_windows` loops `i` from 0 to 199743, appending
   `torch.tensor(ids[i:i+256])` and `torch.tensor(ids[i+1:i+257])`: 399488
   tensors. Setup takes 10.78 s; memory grows by 1068.2 MB.
3. `Batcher(slice_tokens, 256, 32, seed=1337)` keeps the tensor and
   `offsets = arange(256)`. Each `next(device)` samples 32 starts from
   `[0, len(tokens) - 257)`, builds `idx` of shape (32, 256), and returns
   `x = tokens[idx]` and `y = tokens[idx + 1]`. One batch is 8192 tokens.
4. There are 199744 / 32 = 6242 batches; streaming all takes 0.796 s, or
   7844.1 batches/s. Setup is 0.00 s and memory grows by 0.3 MB because the
   token tensor already exists.
5. `TensorDataset` of the first 2048 windows, batch 32, shuffle on, 64
   batches: 0 workers 0.026 s (2506.4 batches/s); 2 workers 2.959 s (21.6);
   4 workers 3.964 s (16.1).

```text
offsets = arange(256)                          # (256,)
starts = randint(0, len(tokens) - 257, (32,))  # (32,)
idx = starts[:, None] + offsets[None, :]       # (32, 256)
x = tokens[idx]                                # (32, 256)
y = tokens[idx + 1]                            # (32, 256)
```

## What changed in the code

No model code. `smalllm/chapters/ch20_pipeline/run.py` measures:
`materialize_windows` (line 59) builds the old lists, `loader_throughput`
(line 77) times a `DataLoader` at one worker count, and `main` (line 99) runs
everything. Defaults: `--context 256`, `--stride 1`, `--slice-tokens 200000`,
`--batch-size 32`, `--max-loader-items 2048`, `--workers 0,2,4`. The slicer is
`Batcher` in `smalllm/core/data.py` (class line 63, `next` line 75).

## Result

(measured on TinyStories, `results/ch20_pipeline_seed1337.json`, CPU, slice of
200,000 tokens, context 256, stride 1):

| Approach | Setup (s) | Memory (MB) | Batches/s |
|---|---|---|---|
| Python list of windows (old) | 10.78 | 1068.2 | n/a |
| Batcher, slice on the fly | 0.00 | 0.3 | 7844.1 |

| DataLoader workers | Batches | Seconds | Batches/s |
|---|---|---|---|
| 0 | 64 | 0.026 | 2506.4 |
| 2 | 64 | 2.959 | 21.6 |
| 4 | 64 | 3.964 | 16.1 |

On-the-fly slicing removes the 10.78 s setup and the 1068.2 MB footprint; 0.3
MB is the measured RSS delta because the token tensor is loaded before timing.
The `DataLoader` rows warn: 2 workers ran at 21.6 batches/s against 2506.4 at
0 workers, and 4 at 16.1, because each item is an index lookup and workers pay
spawn and queue costs. What would change the reader's mind: if `__getitem__`
had to tokenize text or decode images, workers would overlap real CPU work;
and for a corpus too large to materialize, slicing is the only option.

## Run it

```sh
python -m smalllm.chapters.ch20_pipeline.run --corpus data/tinystories_valid.txt
```

## What to notice

A window is a view: keeping the flat tensor means the 200000 tokens exist
once, while the old approach made 399488 tensors whose contents overlap; its
1068.2 MB is far above the Batcher's 0.3 MB.

`Batcher.next` samples starts with replacement on every batch, so windows can
repeat across batches, while a shuffled `DataLoader` visits each of the 2048
windows once per epoch. The timing compares feeding mechanics, not identical
sampling. `Batcher` uses its own `torch.Generator` seeded with the run seed, so
the harness is reproducible.

## Paper

This chapter is a systems measurement, not a result from a research paper. The
numbers come from `smalllm/chapters/ch20_pipeline/run.py` on CPU and are stored
in `results/ch20_pipeline_seed1337.json`.

Background references:

- Murray, Simsa, Klimovic and Indyk (2021), "tf.data: A Machine Learning Data
  Processing Framework", https://arxiv.org/abs/2101.12127. The paper presents
  tf.data and reports that 20% of jobs in its fleet spent more than a third of
  their compute time in the input pipeline, arguing that parallelism, caching
  and static optimization are needed to feed accelerators efficiently.
- PyTorch documentation, "torch.utils.data",
  https://docs.pytorch.org/docs/stable/data.html. The page describes
  `DataLoader` and the `num_workers` process model that the chapter's 0, 2 and
  4 worker sweep varies.

**Paper figure:** [open the figure](../diagrams/ch20_pipeline_paper.html)

The figure compares materialized windows against the on-the-fly Batcher for
startup time and memory, then shows batches per second for the Batcher and
`DataLoader` with 0, 2 and 4 workers. It maps to `materialize_windows`,
`Batcher.next` and `loader_throughput`: 10.78 s and 1068.2 MB for the old list
against 0.00 s and 0.3 MB for the Batcher, and 7844.1 batches/s against
2506.4, 21.6 and 16.1.
