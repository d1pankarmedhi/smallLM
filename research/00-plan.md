# smallLM 101: curriculum plan

A repo that teaches how language models work by showing one model evolve,
chapter by chapter, with every change measured on the same data and metric.

The README becomes the table of contents: a master table where each row is a
chapter, and each chapter isolates one idea (architecture, optimizer, data,
or inference) and shows what it bought in quality, parameters or speed.
Research evidence for every claim is already in the four briefs in this
folder (`01` to `04`).

Nothing is implemented yet. This file is the plan.

## 1. The teaching design

Five rules hold across every chapter:

1. **Fixed harness, swappable model.** Tokenizer, data split, training loop,
   evaluation, generation benchmark and results logging live in
   `smalllm/core/`. A chapter supplies only its model file. A chapter folder
   stays readable on its own, about 100 to 250 lines.
2. **One change per chapter.** Chapters 05 to 14 each differ from the
   chapter 04 baseline by exactly one change, so each row isolates that
   change. Chapter 15 stacks the winners. Every chapter page shows the diff.
3. **Same budget for every comparison.** Same corpus, same token budget
   (steps x batch x context), same seed set, same held-out split. Changing
   the tokenizer is the one chapter allowed to break that, and it does so
   with bits-per-byte, which is tokenizer invariant.
4. **Every number is measured, never typed.** Each run writes
   `results/<chapter>.json` (params, BPB mean and std over 3 seeds, tokens
   per second, peak memory, wall clock). `scripts/render_readme.py` builds the
   master table and each chapter's result box from those files. If a run has
   not happened, the row says `not measured yet`.
5. **Metric first.** The harness lands before the model ladder, so chapter
   one already prints bits per byte, the uniform baseline, and fixed-seed
   samples.

## 2. Evaluation protocol

- **Corpus.** A fixed teaching corpus, chosen once for the whole ladder.
  Proposal: a slice of TinyStories (a few tens of MB), because small models
  produce coherent English there early enough to motivate a beginner. The
  current Gutenberg book stays in the repo as the style comparison for the
  data chapter, and as a tiny smoke-test fixture.
- **Split.** Hold out the last 10% of documents, never trained on.
- **Primary metric.** Bits per byte on contiguous validation chunks:
  `BPB = (CE_nats / ln 2) / bytes_per_token`. Uniform baseline printed
  alongside. Perplexity is reported too, since beginners meet it first.
- **Secondary metric.** Generation quality shown as fixed-seed continuations
  from the same 6 prompts at two temperatures, written to the chapter page.
- **System metrics.** Parameters, tokens/sec for generation with and without
  the KV cache, peak memory, wall-clock to train.
- **Seeds.** One seed per chapter row while the ladder is being built, three
  seeds where a delta lands inside the noise band (the ch04 baseline measured
  0.8665 +- 0.0008 BPB over 3 seeds, so a delta under ~0.002 needs a re-run)
  and for the chapter 15 combined stack. Measured T4 cost: about 9 minutes
  per 20M-token run.
- **Fairness.** The same token budget for all architecture and optimizer
  chapters, roughly 20M tokens per run, which is minutes on a T4. Chapter
  budget is a config field, so a reader on CPU can shrink it.

## 3. The chapter ladder

Forty-three chapters in seven parts, each a folder, a git tag, a docs page,
and a row in the master table. "Gain" columns describe what the chapter is
designed to reveal, not a promised number.

### Part 0: Foundations (earn the transformer)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 00 | `ch00_metric` | The harness: tokenizer, split, BPB, uniform baseline, sample writer | What a language model is scored on, and why loss is not a percentage |
| 01 | `ch01_bigram` | A counting bigram table, no gradient descent | The simplest possible language model; cross-entropy in one lookup |
| 02 | `ch02_mlp` | Embeddings plus a context window, concatenated into an MLP (Bengio 2003) | Learned embeddings; prediction from the last N tokens; why context is limited |
| 03 | `ch03_attention` | Single-head self-attention with a causal mask | Content-dependent weighting; why attention replaced concatenation |
| 04 | `ch04_transformer` | Multi-head, feed-forward, residual, LayerNorm, stacked blocks (the repo as it stands today, with naive generation) | The GPT-2 architecture end to end; the KV cache arrives in chapter 23 |

Baseline chapter 04 is the current repo code, ported into the new layout with
its known bugs fixed (AMP clipping order, data split round trip, dataset
materialization, schedule floor).

### Part 1: Architecture (a better model at the same token budget)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 05 | `ch05_tying` | Embedding and output head share one matrix, then reinvest the freed parameters in depth | Parameter budgets are a design choice: 44% of this model was vocabulary |
| 06 | `ch06_norm` | RMSNorm replaces LayerNorm; optional QK-norm | What normalization is for, and the modern default |
| 07 | `ch07_sdpa` | Manual attention math replaced by `scaled_dot_product_attention` | Same math, fused kernels; throughput is a separate axis from quality |
| 08 | `ch08_swiglu` | ReLU 4x MLP to SwiGLU, parameter matched | Gating and the 8/3 expansion rule (Shazeer 2020) |
| 09 | `ch09_rope` | Learned absolute positions to RoPE | Why rotary positions took over, and the tiny-scale caveat |
| 10 | `ch10_alibi` | RoPE to ALiBi: no position table, a distance penalty in the softmax | The other position family, and extrapolation beyond the training length |
| 11 | `ch11_gqa` | Multi-head to grouped-query and multi-query attention | KV heads, cache memory, and when it does not matter |
| 12 | `ch12_shape` | Width versus depth at a fixed parameter count | The deep-thin result (MobileLLM 2024) |
| 13 | `ch13_vocab` | 50k GPT-2 BPE to an 8k BPE trained on the corpus | The vocabulary trade: parameters, sequence length, and BPB as the fair judge |
| 14 | `ch14_mla` | Multi-head KV cache to a low-rank latent cache with up-projections (DeepSeek MLA) | How far cache compression can go, and what it costs in FLOPs |
| 15 | `ch15_modern` | The combined stack: tying, RMSNorm, RoPE, SwiGLU, GQA | The LLaMA-style tiny model against the chapter 04 baseline |

### Part 2: Optimization (same model, cheaper and better training)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 16 | `ch16_schedule` | Scaled residual init, shorter warmup, cosine versus WSD schedule, learning-rate sweep | Schedules and the shape of a loss curve |
| 17 | `ch17_optimizer` | AdamW parameter groups (no decay on 1-D tensors), then Muon for 2-D matrices | What an optimizer actually does; why Muon is news (2024/2025) |
| 18 | `ch18_precision` | Mixed precision with GradScaler, fused AdamW, `torch.compile`, one fused qkv projection; activation checkpointing as a measured memory-for-time trade | Where the speed actually goes on real hardware, and what memory costs |
| 19 | `ch19_batch` | Gradient accumulation: same math as a big batch on a small GPU; effective batch size and LR scaling; a memory table | Batch size is a memory decision before it is a quality decision |
| 20 | `ch20_pipeline` | Token tensor with on-the-fly windows, document packing; DataLoader workers and pinned memory, measured | The input pipeline as a bottleneck; Windows spawn versus Linux workers |
| 21 | `ch21_data` | Corpus size curve, dedup, and the duplicate-fraction experiment; Gutenberg versus TinyStories | Data quality and quantity dominate architecture at this scale |
| 22 | `ch22_regularization` | Dropout, weight decay, epochs and early stopping, read off the train/val gap; curriculum and sequence-length schedule as a measured side experiment | Overfitting when a model sees 1,000 epochs of one book |

### Part 3: Inference (same model, faster generation)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 23 | `ch23_kv_cache` | Full recompute per token to a KV cache with prefill and single-token decode | The headline 4x speedup, traced through the shapes and the mask |
| 24 | `ch24_static_cache` | Per-step `torch.cat` to a preallocated cache buffer, plus `inference_mode` | Memory layout and launch overhead |
| 25 | `ch25_last_logits` | Output head on the last position only | Why the vocabulary projection, not attention, dominates this model |
| 26 | `ch26_sampling` | Temperature, top-k, top-p, repetition penalty, end-of-text stopping | Decoding strategies and why generation quality is partly a sampling choice |
| 27 | `ch27_speculative` | Prompt-lookup n-gram drafting, then a tiny draft model from an earlier chapter | Lossless speedup and the acceptance ratio |
| 28 | `ch28_quantization` | Weight-only int8 and int4; KV cache int8 and int4 as a measured side experiment | What quantization costs, and when the measurement says skip it |
| 29 | `ch29_batching` | Batched generation with per-sequence positions | Latency versus throughput |

### Part 4: Long context (why the window is a design choice)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 30 | `ch30_long_context` | Generate well past the training length: position scaling, then the failure modes | What breaks when text outgrows the training window |
| 31 | `ch31_sliding_window` | Full attention to sliding-window attention (Mistral) | Sparse attention as a memory and distance trade |
| 32 | `ch32_sinks` | Keep the first 4 tokens: attention sinks (StreamingLLM) | Why eviction without a sink collapses, and what the sink absorbs |
| 33 | `ch33_eviction` | KV eviction policies: H2O heavy hitters and SnapKV, measured on memory and BPB | What you lose when you throw away the cache, and how to choose what to keep |

### Part 5: Serving (many requests at once)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 34 | `ch34_paged` | Contiguous per-sequence cache to a page pool and block tables (vLLM paged attention, in ~80 readable lines) | Memory fragmentation under mixed prompt lengths, and why the page table won |
| 35 | `ch35_serving` | One request at a time to continuous batching and chunked prefill | Latency versus throughput for interleaved prefill and decode |
| 36 | `ch36_prefix` | Cache the shared system prompt across requests | What prefix caching saves, and when it saves nothing |

### Part 6: Scaling and frontier (optional, each with the honest caveat from the briefs)

| Ch | Folder | What changes | What the reader learns |
|---|---|---|---|
| 37 | `ch37_distillation` | Train against GPT-2 soft targets | Distillation, and the domain-mismatch trap at 7M to 19M students |
| 38 | `ch38_mtp` | Extra heads predicting t+2, t+3 | Multi-token prediction and its data regime |
| 39 | `ch39_recurrence` | Shared blocks instead of unique layers (MobileLLM style) | Depth without parameters |
| 40 | `ch40_scaling` | Corpus size and model size sweeps on the same harness | A first taste of scaling curves |
| 41 | `ch41_mup` | Learning-rate sweep at width 64, 128 and 256 under standard parameterization and under muP | Why the best learning rate moves with width, and how muP makes it transfer |
| 42 | `ch42_moe` | Dense FFN to a tiny mixture of experts with top-2 routing | Same FLOPs, more parameters: how frontier models spend their budget |

## 4. Repo layout after the rewrite

```
smalllm/
  core/            tokenizer, data, train, evaluate, generate, bench, results
  chapters/        ch00_metric ... ch42_moe, one folder each
  configs/         ch04.yaml, ch15.yaml, ...
  data/            prepare_data.py, data.txt (smoke fixture)
  results/         one JSON per chapter run
  docs/            one page per chapter, plus the master table source
  scripts/         colab_run.sh, render_readme.py, smoke_test.sh
  README.md        title, the pitch, the master table, chapter links
```

The old `smalllm/` package becomes `core/`; benchmark and `main.py` are
replaced by one CLI (`python -m smalllm.train --config ...`,
`--eval`, `--bench`, `--generate`).

Each chapter page (`docs/ch05_tying.md`) follows one template: the question,
the diff, the idea in plain words, the citation, the result box rendered
from `results/`, one sample output, and the question the next chapter
answers.

## 5. Colab plan

Training and the recorded measurements run on Colab through
`google-colab-cli` (Linux and macOS only, CLI needs Python 3.12 or newer).

This machine is Windows with Python 3.10, so the CLI has to run from WSL2
(Ubuntu 24.04, which ships Python 3.12) or from another machine. Steps:

```sh
# one time, inside WSL2 or on Linux/macOS
uv tool install google-colab-cli
colab auth                       # or --auth=adc via gcloud application-default login

# per work session
colab new -s smalllm --gpu T4
colab exec -s smalllm -- python -c "import torch; print(torch.cuda.get_device_name(0))"
colab exec -s smalllm -- git clone <repo> /content/smalllm
colab exec -s smalllm -- pip install -r /content/smalllm/requirements.txt
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters 04,05
colab download -s smalllm /content/smalllm/results/ch05_tying.json ./results/
colab stop -s smalllm
```

Notes from the CLI docs: a session is a live kernel, so state persists across
`colab exec` calls; the default working directory is `/content`; `--timeout`
is an idle limit, so long runs should print progress (they do) or pass
`colab run --gpu T4` for a one-shot ephemeral VM. Accelerator provisioning is
gated by per-account quota, so step one is to confirm a T4 session actually
gets a GPU; if it does not, the plan falls back to CPU sessions with a
smaller chapter token budget, and the tables record the hardware in each row.

## 6. Order of implementation

1. **Colab access check** (parallel with 2): install the CLI, auth, confirm a
   GPU session.
2. **Harness**: `core/` ported and cleaned, `evaluate.py` with BPB and
   fixed-seed samples, results JSON, `render_readme.py`, smoke test.
3. **Part 0**: chapters 00 to 04. Chapter 04 is the current repo.
4. **Part 1**: chapters 05 to 15.
5. **Part 2**: chapters 16 to 22.
6. **Part 3**: chapters 23 to 29.
7. **Part 4**: chapters 30 to 33.
8. **Part 5**: chapters 34 to 36.
9. **Part 6**: chapters 37 to 42, then README as the full table of contents
   with measured rows.
10. Every chapter: run on Colab at 3 seeds, commit the JSON, render the table,
    write the chapter page.

## 7. Where the earlier skips went

Under the first plan the test was "does this pay off on a 14M model?" and most
items failed it. Under the teaching test the question is "does this teach a
real technique the field uses, with an honest measurement?" Nearly all of
them pass, and several make better chapters precisely because the honest
answer is that the win is zero at this size.

| Earlier skip | Now | What makes the lesson visible |
|---|---|---|
| MLA | Chapter 14 | Cache bytes before and after, BPB and step time at equal budgets |
| ALiBi | Chapter 10 | Extrapolation: train at one length, evaluate at twice that |
| Attention sinks | Chapter 32 | Generate past 512 tokens with and without 4 sink tokens |
| Sliding window | Chapter 31 | Memory and BPB trade at a long window |
| H2O, SnapKV eviction | Chapter 33 | Policy comparison on cache size and BPB |
| Paged attention | Chapter 34 | Block tables, fragmentation under mixed prompt lengths |
| Chunked prefill | Chapter 35 | Long-prompt latency with interleaved prefill and decode |
| Prefix caching | Chapter 36 | Repeated system prompt, prefill time saved |
| muP | Chapter 41 | Best LR at width 64, 128, 256 with and without muP |
| Gradient accumulation | Chapter 19 | Two micro-batches versus one big batch, loss check plus memory table |
| Activation checkpointing | Chapter 18 | Same memory, more context, time cost measured |
| DataLoader workers, pinned memory | Chapter 20 | Input pipeline throughput with 0, 2, 4 workers on Colab Linux |
| Curriculum, length schedules | Chapter 22 side experiment | Measured result reported either way |
| KV cache int4 | Chapter 28 side experiment | Byte savings against BPB loss at 512 context |
| Weight-only int8 | Chapter 28 | Quality, latency, and the sm75 hardware caveat |
| Dedup and quality filtering | Chapter 21 | Duplicate-fraction experiment and the corpus curve |
| QK-norm | Chapter 06 | Optional stability variant, measured |

Still not built, kept as text with reasons:

- **Custom FlashAttention kernels**: SDPA in chapter 07 teaches the concept
  and calls the fused kernel.
- **Learned draft heads (EAGLE, Medusa)**: explained in chapter 27 next to
  prompt-lookup and a real tiny draft model.
- **Distributed training, FSDP, tensor parallelism**: no multi-GPU story at
  14M params; reading pointer only.
- **Training recipes that need billion-token budgets**: the frontier chapters
  run at teaching scale, and note where the published evidence starts.

## 8. Decisions, resolved

1. **Corpus**: TinyStories. The `valid` split file from
   `roneneldan/TinyStories` (`TinyStoriesV2-GPT4-valid.txt`, 22.5 MB) is
   reachable from here and is the planned teaching corpus; Gutenberg stays
   for the data comparison chapter.
2. **Colab**: already installed and working. `google-colab-cli` 0.7.5 as a uv
   tool on Windows (`colab.exe`), auth token present, `colab sessions` reaches
   the server. A probe session with `--gpu T4` came up READY and reported
   Python 3.13.18, torch 2.14.1+cu130, Tesla T4 14.6 GB, sm 7.5, git
   present. Compute unit balance is 0.00, so GPU use depends on the free-tier
   quota; recheck per run.
3. **Budget**: 20M tokens per chapter, 3 seeds for the rows that go in the
   final table.
4. **Scope**: Parts 0 to 3 first, then Parts 4 to 6 as follow-on.
