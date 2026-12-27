<div align="center">
<h1>smallLM 101</h1>
<p>A language model that improves one measured change at a time.<br>
Same data, same harness, same metric. Watch a counting table become a transformer,
then get faster, smaller and better, with every claim checked against a number.</p>

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or newer">
<img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.7.1">
<img src="https://img.shields.io/badge/chapters-30-informational" alt="30 chapters built, 43 planned">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">

<p><a href="https://d1pankarmedhi.github.io/smallLM/">Read the book online as a textbook</a></p>

</div>

## What is a large language model?

A large language model (LLM) is a program that has learned to predict the next
token of text. A tokenizer cuts text into token ids, a stack of transformer
blocks turns those ids into one score (logit) per token in the vocabulary, and
generation samples a token, appends it to the context, and repeats. Training
runs the same forward pass on real text, compares the scores with the true next
token using cross entropy, and updates the weights by gradient descent. GPT-3,
with 175 billion parameters, uses this basic design; so does the 14.6 million
parameter model in this repository.

This book builds that model from an empty file and measures every change. It
starts with counting baselines (uniform, unigram, bigram), adds an MLP and then
one attention head, and arrives at a transformer. After that, each chapter makes
one change to the architecture, training setup, or generation path and reports
the result in bits per byte under the same 20M-token TinyStories budget.
Negative results stay in the ladder, and no pretrained weights are used
anywhere.

The reference diagram and the full introduction are on the book site:
<https://d1pankarmedhi.github.io/smallLM/#llm>. The figure on its own:
[docs/diagrams/llm_reference.html](docs/diagrams/llm_reference.html).

It is written for readers who know some Python and basic algebra. No machine
learning background is assumed; every term is defined when it first appears.

## What this is

An LLM 101 in code. One repo, one dataset, one metric, and a ladder of 30
chapters (43 planned) where each chapter makes **one** change to the model and
reports what that change bought.

- The corpus is the 22.5 MB TinyStories validation split: 5,256,022 training
  tokens, 276,632 held-out tokens, 4.07 bytes per token under GPT-2 BPE.
- The metric is **bits per byte** on non-overlapping held-out chunks.
  `BPB = (cross entropy in nats / ln 2) / bytes per token`. It does not depend
  on the tokenizer, so a 50k-vocab model and an 8k-vocab model are comparable.
- Every chapter trains on the same 20M-token budget with the same harness,
  on either a T4 GPU (about 9 minutes per run) or CPU for the smoke tests.
- One seed per row. The baseline was measured over 3 seeds at
  `0.8665 +- 0.0008`, so treat deltas under about 0.002 as noise.

Chapters 00 to 04 build up to the transformer. Chapters 05 to 15 each change one
architecture decision against the chapter 04 baseline, and chapter 15 stacks the
winners. Chapters 16 to 22 tune training and data. Chapters 23 to 29 make
generation faster without touching the weights.

Every chapter has two figures: the chapter diagram that shows the measured
change, and a paper figure redrawn from the cited paper's relevant diagram or
method. Each chapter ends with a Paper section naming the primary references
with links.

## The ladder

<!-- RESULTS:START -->
| Ch | What changes | Params | Val BPB | Seeds | Train tok/s | Wall time | Device |
|---|---|---|---|---|---|---|---|
| 00 | The instrument: tokenizer, split, bits per byte, uniform and unigram baselines | - | 2.0799 | 1 | - | - | cpu |
| 01 | Counting bigram table with backoff, no gradients | 268,268 | 1.3245 | 1 | - | 7s | cpu |
| 02 | Fixed-window MLP language model (Bengio 2003) | | not measured yet | | | | |
| 03 | Single-head causal attention | | not measured yet | | | | |
| 04 | Transformer baseline: multi-head, residual, LayerNorm, 8 blocks | 14,564,945 | 0.8665 +- 0.0008 | 3 | 35,963 | 556s | Tesla T4 |
| 05 | Weight tying between embedding and output head | 8,081,792 | 0.8571 | 1 | 37,460 | 534s | Tesla T4 |
| 06 | RMSNorm instead of LayerNorm | 14,562,769 | 0.8681 | 1 | 35,022 | 571s | Tesla T4 |
| 07 | Fused scaled dot-product attention | 14,564,945 | 0.8652 | 1 | 63,325 | 316s | Tesla T4 |
| 08 | SwiGLU gated MLP, parameter matched | 14,568,017 | 0.8379 | 1 | 35,567 | 562s | Tesla T4 |
| 09 | Rotary position embeddings (RoPE) | 14,499,409 | 0.7999 | 1 | 35,285 | 567s | Tesla T4 |
| 10 | ALiBi: distance penalty instead of position embeddings | | not measured yet | | | | |
| 11 | Grouped-query attention: 2 KV heads for 8 query heads | 14,368,337 | 0.8826 | 1 | 36,106 | 554s | Tesla T4 |
| 12 | Deep and thin at the same parameter count (43 layers, width 96) | 14,545,681 | 0.8112 | 1 | 9,822 | 2036s | Tesla T4 |
| 13 | 8k BPE vocabulary trained on the corpus | 3,754,240 | 0.8636 | 1 | 55,136 | 363s | Tesla T4 |
| 14 | Latent KV cache, 4x smaller per-token cache (MLA) | 14,499,409 | 0.9136 | 1 | 35,904 | 557s | Tesla T4 |
| 15 | Combined modern stack: tying, RMSNorm, SDPA, SwiGLU, RoPE, GQA | 7,820,544 | 0.7926 | 1 | 60,997 | 328s | Tesla T4 |
| 16 | Scaled residual init, shorter warmup, cosine vs WSD | 14,564,945 | 0.8465 | 1 | 35,822 | 558s | Tesla T4 |
| 17 | Weight decay groups: no decay on 1D params | 14,564,945 | 0.8621 | 1 | 35,807 | 558s | Tesla T4 |
| 17b | Muon optimizer for hidden matrices (AdamW for embedding/head) | 14,564,945 | 0.7679 | 1 | 30,618 | 653s | Tesla T4 |
| 18 | Fused qkv, fused AdamW, activation checkpointing, opt-in compile | 14,564,945 | 0.8659 | 1 | 36,726 | 544s | Tesla T4 |
| 19 | Gradient accumulation: effective batch 64 on the same token budget | 14,564,945 | 1.0596 | 1 | 36,737 | 544s | Tesla T4 |
| 20 | Input pipeline: materialized windows vs on-the-fly Batcher, DataLoader workers | - | see chapter page | 1 | - | - | cpu |
| 21 | Data size and duplication: 10/25/50/100% and 2x/4x copies with counting models | - | see chapter page | 1 | - | - | cpu |
| 22 | Dropout and weight decay sweep via config overrides | | not measured yet | | | | |
| 23 | KV cache: prefill once, decode one token at a time | | not measured yet | | | | |
| 24 | Static preallocated cache, no per-step torch.cat | | not measured yet | | | | |
| 25 | Output head on the last position only | | not measured yet | | | | |
| 26 | Decoding controls: temperature, top-k, top-p, repetition penalty, EOS stop | | not measured yet | | | | |
| 27 | Prompt-lookup speculative decoding, lossless under greedy | | not measured yet | | | | |
| 28 | Weight-only int8 and int4 quantization, measured on BPB | | not measured yet | | | | |
| 29 | Batched generation with per-row EOS stopping | | not measured yet | | | | |

<!-- RESULTS:END -->

The same table rendered from JSON lives in [docs/RESULTS.md](docs/RESULTS.md).
Numbers marked "not measured yet" are chapters whose code exists but whose T4 run
has not happened.

## Chapters

Every chapter links to one diagram page under `docs/diagrams/<id>.html`. The
figures are self-contained HTML with inline SVG, rendered from
`scripts/diagram_specs/<id>.py` by `scripts/build_diagram.py` with the
Diagram Design skill's shipped default light skin (paper `#f5f5f5`, ink
`#2d3142`, accent `#bf4520`); restyling is one change in
`scripts/diagram_kit.py`.

### Part 0: earn the transformer

| Ch | Chapter | Page | What it teaches |
|---|---|---|---|
| 00 | The instrument | [docs](docs/chapters/ch00_metric.md) | Tokenizer, split, BPB, uniform and unigram baselines |
| 01 | Counting bigram | [docs](docs/chapters/ch01_bigram.md) | The simplest language model: count pairs, no gradients |
| 02 | Fixed-window MLP | [docs](docs/chapters/ch02_mlp.md) | Embeddings plus a context window (Bengio 2003) |
| 03 | Single-head attention | [docs](docs/chapters/ch03_attention.md) | Content-dependent weighting with a causal mask |
| 04 | Transformer baseline | [docs](docs/chapters/ch04_transformer.md) | Multi-head, residual, LayerNorm, 8 blocks (GPT-2 style) |

### Part 1: architecture, one change at a time

| Ch | Chapter | Page | What it teaches |
|---|---|---|---|
| 05 | Weight tying | [docs](docs/chapters/ch05_tying.md) | Share the embedding and the output head, drop 44% of the parameters |
| 06 | RMSNorm | [docs](docs/chapters/ch06_norm.md) | Normalization without the mean or the bias |
| 07 | Fused attention (SDPA) | [docs](docs/chapters/ch07_sdpa.md) | Same math, one fused kernel, half the wall time |
| 08 | SwiGLU | [docs](docs/chapters/ch08_swiglu.md) | A gated MLP, parameter matched |
| 09 | RoPE | [docs](docs/chapters/ch09_rope.md) | Position as rotation of queries and keys |
| 10 | ALiBi | [docs](docs/chapters/ch10_alibi.md) | Position as a distance penalty instead of a table |
| 11 | GQA | [docs](docs/chapters/ch11_gqa.md) | Two KV heads shared by eight query heads |
| 12 | Deep and thin | [docs](docs/chapters/ch12_shape.md) | 43 layers at width 96 for the same parameter count |
| 13 | 8k vocabulary | [docs](docs/chapters/ch13_vocab.md) | A BPE tokenizer trained on the corpus itself |
| 14 | Latent cache (MLA) | [docs](docs/chapters/ch14_mla.md) | Store a low-rank latent per token, rebuild K and V on the fly |
| 15 | Modern stack | [docs](docs/chapters/ch15_modern.md) | Tying + RMSNorm + SDPA + SwiGLU + RoPE + GQA combined |

### Part 2: training and data

| Ch | Chapter | Page | What it teaches |
|---|---|---|---|
| 16 | Init and schedule | [docs](docs/chapters/ch16_schedule.md) | Scaled residual init, shorter warmup, cosine vs WSD |
| 17 | Weight decay groups | [docs](docs/chapters/ch17_optimizer.md) | No decay on biases and norm vectors |
| 17b | Muon | [docs](docs/chapters/ch17_muon.md) | Orthogonalized updates for hidden matrices |
| 18 | Precision and speed | [docs](docs/chapters/ch18_precision.md) | Fused qkv, fused AdamW, activation checkpointing |
| 19 | Gradient accumulation | [docs](docs/chapters/ch19_batch.md) | An effective batch of 64 on the same token budget |
| 20 | Input pipeline | [docs](docs/chapters/ch20_pipeline.md) | Materialized windows vs slicing on the fly, DataLoader workers |
| 21 | Data size and duplication | [docs](docs/chapters/ch21_data.md) | 10% to 100% of the corpus, and 2x and 4x copies |
| 22 | Regularization sweep | [docs](docs/chapters/ch22_regularization.md) | Dropout and weight decay as config overrides |

### Part 3: inference

| Ch | Chapter | Page | What it teaches |
|---|---|---|---|
| 23 | KV cache | [docs](docs/chapters/ch23_kv_cache.md) | Prefill once, decode one token at a time |
| 24 | Static cache | [docs](docs/chapters/ch24_static_cache.md) | Preallocated buffers instead of `torch.cat` per step |
| 25 | Last-position logits | [docs](docs/chapters/ch25_last_logits.md) | Do not project 512 positions to keep one |
| 26 | Decoding controls | [docs](docs/chapters/ch26_sampling.md) | Temperature, top-k, top-p, repetition penalty, EOS stop |
| 27 | Speculative decoding | [docs](docs/chapters/ch27_speculative.md) | Draft with n-gram lookup, verify in one pass |
| 28 | Quantization | [docs](docs/chapters/ch28_quantization.md) | Weight-only int8 and int4, priced in BPB |
| 29 | Batched generation | [docs](docs/chapters/ch29_batching.md) | Throughput per row and per-row EOS handling |

### Parts 4 to 6: planned

Long context (sliding window, attention sinks, KV eviction), serving (paged KV
cache, continuous batching, chunked prefill, prefix caching) and frontier
pages (distillation, multi-token prediction, depth recurrence, scaling curves,
muP, mixture of experts). See [research/00-plan.md](research/00-plan.md) for the
full 43-chapter outline and the evidence behind each item.

## What the measurements say so far

Every number below is from the table above or from a chapter's own results
JSON.

**Architecture**
- The best single change is **Muon**, the optimizer: `0.7679` against the
  baseline `0.8665` (`-0.099`). Mechanics are a chapter-17 thing, not an
  architecture trick.
- **RoPE** is the best architecture change: `0.7999` (`-0.067`). An early
  **ALiBi** run scored `0.8837`, but a bug in its mask zeroed the causal bias,
  so that run only showed chapter 04 without position embeddings. The mask is
  fixed and chapter 10 awaits a new T4 run; see `results/invalid/README.md`.
- **SwiGLU** (`0.8379`) and **scaled residual init** (`0.8465`) both helped.
- **Deep and thin** (43 layers, width 96, same parameter count) reached
  `0.8112` in 34 minutes; the width-128 baseline reached `0.8665` in 9. Deep
  helps quality and costs wall time.
- **Weight tying** cut the model from 14.56M to 8.08M parameters and improved
  BPB to `0.8571`. The stacked **modern stack** (7.82M parameters) reached
  `0.7926` and ran in 328 s, faster than the baseline's 556 s.
- Things that did **not** help at this scale: RMSNorm (`0.8681`, inside
  noise), **GQA** (`0.8826`) and **MLA** (`0.9136`). The KV cache is 4 MB
  against 32 MB of weights, so compressing it trades quality for something
  nobody is short of here.
- **Fused SDPA** changed quality not at all (`0.8652`) and nearly doubled
  training throughput (63k vs 36k tokens/s). Same math, different hardware use.
- An **8k BPE vocabulary** matched the baseline (`0.8636`) with 74% fewer
  parameters (3.75M) and ran warm-up free in 363 s.

**Training and data**
- Weight-decay groups: small gain (`0.8621`). **Gradient accumulation** at a
  fixed token budget was much worse (`1.0596`) because it made 4x fewer
  optimizer steps with the same learning rate; the lesson is about step
  count, not about large batches being bad.
- The **input pipeline**: materializing sliding windows as Python tensors cost
  10.8 s of setup and 1.07 GB of RAM on 200k tokens. The harness's on-the-fly
  slicer costs 0.0 s and 0.3 MB and serves 7,844 batches/s. DataLoader workers
  were slower here (2,506 batches/s at 0 workers against 21.6 at 2), because
  there is nothing per-sample to parallelize.
- **More data helps**: the counting bigram reaches `1.8038` BPB on 10% of the
  corpus and `1.4783` on 100%. **Duplicating** the same tokens hurts the bigram
  (`1.5011` at 2x, `1.5252` at 4x) while the unigram nudges down: repetition
  helps memorization, not generalization.

**Inference** (from `scripts/bench_generation.py`, CPU, 2 layers x 64 wide,
random weights, batch 1, greedy, 100 new tokens)

| Path | ms/token | tokens/s | matches baseline |
|---|---|---|---|
| ch04 naive loop | 8.09 | 123.68 | baseline |
| ch23 KV cache | 4.42 | 225.99 | yes |
| ch24 static cache | 4.32 | 231.74 | yes |
| ch25 last-position head | 4.74 | 210.95 | yes |
| ch27 speculative | 5.98 | 167.21 | yes |
| ch29 batching | 5.98 | 167.28 | yes |

The KV cache is the big win on the decode path, and every path produces the
exact same greedy tokens, which is the correctness check that makes the
comparison meaningful.

## How to run

```sh
pip install -r requirements.txt          # torch 2.7.1, tiktoken, tokenizers, matplotlib, tqdm
python data/prepare_tinystories.py       # downloads the 22.5 MB teaching corpus
python data/prepare_tokenizer.py         # trains the 8k BPE for chapter 13

# one chapter, CPU smoke test (small config)
python -m smalllm.core.train --chapter ch04_transformer --device cpu \
  --budget-tokens 32000 --set batch_size=4 --set context_size=64 \
  --set n_embd=32 --set n_head=4 --set n_layer=1

# one chapter, full T4 run
python -m smalllm.core.train --chapter ch04_transformer --seed 1 --device cuda

# a chapter on another corpus, with flag overrides
python -m smalllm.core.train --chapter ch13_vocab --corpus data/tinystories_valid.txt \
  --set vocab_size=8192 --set tokenizer_path=data/tokenizer_8k.json

# several chapters over several seeds, then the table
python scripts/run_chapters.py --chapters ch04_transformer,ch05_tying --seeds 1,2,3
python scripts/results_table.py          # rebuilds docs/RESULTS.md and the README table

# rebuild the GitHub Pages textbook under docs/ (index.html, book/, assets/)
python scripts/build_site.py
```

Chapters 00, 01, 20 and 21 are standalone scripts run as modules
(`python -m smalllm.chapters.ch00_metric.run`, `ch01_bigram.run`,
`ch20_pipeline.run`, `ch21_data.run`).

On Colab (T4), the session flow is `colab new -s smalllm --gpu T4`, clone the
repo into `/content/smalllm`, `pip install tiktoken tokenizers`, download the
data, run the train command, `colab download` the results, `colab stop -s
smalllm`. Free-tier T4 quota runs out; the results in this repo were collected
across sessions and committed as JSON.

## How the measurement works

- **Split.** The last 5% of the token stream is the held-out slice, never
  trained on. Bytes per token is measured on that slice itself.
- **Eval.** Non-overlapping chunks of `context_size`, spread evenly across the
  slice, cross entropy pooled over all tokens, converted to BPB.
- **Budget.** `budget_tokens // (batch_size * context_size * grad_accum)`
  optimizer steps. Batch is 16 everywhere (batch 32 out-of-memory on a 4 GB
  T4 because logits alone are 1.65 GB at fp16).
- **Seeds.** One per row during the build, three for the baseline. Re-run with
  `--seeds 1,2,3` when a delta lands inside the noise band.
- **No hand-typed numbers.** `results/<chapter>_seed<seed>.json` holds the run
  and `results/<chapter>.json` the aggregate; the tables are rendered from them.
  A row with no JSON prints "not measured yet".

## Repository layout

```
smalllm/
  core/       tokenizer, data, metrics, evaluate, sampling, generate,
              optim (AdamW, Muon, WSD), train CLI, checkpoint, results
  chapters/   one folder per chapter (model.py, or run.py for the counting ones)
data/         prepare_tinystories.py, prepare_tokenizer.py, data.txt (small fixture)
docs/         the GitHub Pages textbook (index.html, book/, assets/, .nojekyll),
              RESULTS.md, chapters/<id>.md (prose source), diagrams/<id>.html
DESIGN.md     design direction for the textbook site (palette, type, dials)
scripts/      run_chapters.py, results_table.py, bench_generation.py,
              build_diagram.py, diagram_kit.py, diagram_specs/
results/      measured JSON per chapter and seed, checkpoints stay untracked
research/     00-plan.md and the four evidence briefs behind the plan
```

## Honest limits

- 14.6M parameters on 5.2M tokens of TinyStories. It will produce coherent
  simple stories and nothing more. There are no downstream benchmarks here on
  purpose; BPB on the held-out slice is the honest metric at this size.
- One seed for most rows, so deltas under ~0.002 are noise.
- The inference speed table above is CPU and random weights, a shape
  comparison of the decoding paths, not a tuned GPU benchmark.
- Chapters 02, 03, 10 and 22 have code but no valid measured row yet (T4
  quota); chapter 10's first run is invalidated under `results/invalid/`.

## License

MIT. See `LICENSE`.

## Acknowledgements

The baseline model is a direct descendant of GPT-2 and Karpathy's nanoGPT.
TinyStories (Eldan and Li, 2023) is the corpus that makes tiny models produce
readable text. Each chapter page cites the paper or implementation it is based
on: Press and Wolf 2017 (tying), Zhang and Sennrich 2019 (RMSNorm), Shazeer
2020 (SwiGLU), Su et al. 2021 (RoPE), Press et al. 2022 (ALiBi), Ainslie et al.
2023 (GQA), DeepSeek 2024 (MLA), Liu et al. 2024 (MobileLLM), Jordan et al.
2024 (Muon), Hu et al. 2024 (WSD), Kwon et al. 2023 (paged attention), and
Leviathan et al. 2023 (speculative decoding).
