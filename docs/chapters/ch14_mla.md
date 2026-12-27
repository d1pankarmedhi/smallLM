# Chapter 14: Latent KV cache (MLA)

**Diagram:** [open the figure](../diagrams/ch14_mla.html)

## First principles

In chapter 04 attention, each token is a 128-number vector. Three learned
projections turn it into a query, key and value of 128 numbers each, split
into 8 heads of 16, giving shape `(B, 8, T, 16)` for B sequences of length T.
Scores are `q @ k.T / sqrt(16)`, shape `(B, 8, T, T)`; softmax weights average
the values.

Generating one token at a time (chapter 23) keeps keys and values for earlier
tokens in a KV cache. With chapter 04's defaults each token needs keys and
values for 8 heads: 2 x n_embd = 2 x 128 = 256 numbers per layer, or 2,048
numbers across 8 layers. A 512-token context holds 512 x 2,048 = 1,048,576
numbers, 4 MB in float32, per sequence. The cache grows with batch, context and
layers while weights stay fixed, so it becomes the memory limit for long
generation.

This chapter compresses what is stored instead.

## The idea

Store one small latent per token and rebuild keys and values when needed.
`kv_down` maps the 128-number hidden state to 64 numbers, called `c_kv`;
`k_up` and `v_up` map those 64 numbers back to 128-number keys and values. The
cache stores 64 numbers instead of 256 per token per layer, 4x smaller. This is
the teaching form of DeepSeek-V2's Multi-head Latent Attention (2024), without
decoupled RoPE and per-head ranks.

## Step by step

1. Start with hidden states `x` of shape `(B, T, 128)`.
2. `c_kv = kv_down(x)` has shape `(B, T, 64)`; its weight is `(64, 128)`.
3. `q = q_proj(x)` is `(B, T, 128)`, reshaped to `(B, 8, T, 16)`.
4. `k = k_up(c_kv)` and `v = v_up(c_kv)` are each `(B, T, 128)`, reshaped to
   `(B, 8, T, 16)`; each up weight is `(128, 64)`.
5. Run chapter 04's attention math on these `q`, `k`, `v`.
6. At inference keep only `c_kv`: a 512-token sequence becomes 512 x 64 x 8 =
   262,144 numbers (1 MB in float32) instead of 1,048,576 (4 MB). Rebuilding
   `k` and `v` adds two matrix multiplies per layer.

```
c_kv = kv_down(x)          # (B, T, 64)   stored in the cache
k    = k_up(c_kv)          # (B, T, 128) -> (B, 8, T, 16)
v    = v_up(c_kv)          # (B, T, 128) -> (B, 8, T, 16)
```

## What changed in the code

`smalllm/chapters/ch14_mla/model.py`: `kv_latent = 64` in Config line 34;
`kv_down` line 45, `k_up` line 46 and `v_up` line 47 replace `k_proj` and
`v_proj`; forward lines 58-72 compute `c_kv` and rebuild `k` and `v`. The rest
is chapter 04. Parameters move from 14,564,945 to 14,499,409:
per layer the old `k_proj` and `v_proj` held 32,768 weights, while the three
new projections hold 24,576 (8,192 each), saving 65,536 over 8 layers.

## Result

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.9136 |
| Uniform BPB | 3.837 |
| Wall time (s) | 557.0 |
| Train tokens/s | 35904.0 |
| Device | Tesla T4 |

0.9136 is 0.0471 above the 0.8665 baseline at the same 20M token budget, far
larger than the 0.0008 seed std, so the 64-number bottleneck has a real
quality cost. Wall time (557.0 s against 556.0 s), tokens/s (35,904.0 against
35,962.8) and peak memory (6,981.7 MB against 6,987.6 MB) are unchanged,
because training stores no KV cache across steps. What should change the
reader's mind: a larger `kv_latent`, such as 128 for a 2x smaller cache, or a
long-context evaluation.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch14_mla
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch14_mla --seed 1 --device cuda`.

## What to notice

The cache saving is an inference effect: training rebuilds `k` and `v` for
every position each step, so peak GPU memory matches chapter 04's. The 4x
smaller cache would show up in chapter 23's generation loop.

The bottleneck is shared across heads: one 64-number `c_kv` feeds a
128-number key vector and a 128-number value vector, split across all 8 heads,
so the rank limit is 64. Full MLA adds decoupled RoPE and per-head ranks to
recover quality.

Keeping the learned absolute position embeddings isolates the cache change.

## Paper

- DeepSeek-AI (2024), "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model", https://arxiv.org/abs/2405.04434. Introduces Multi-head Latent Attention (MLA), which compresses keys and values into a latent vector `c_KV` to shrink the KV cache during inference, and pairs it with DeepSeekMoE. The paper reports that DeepSeek-V2 reduces the KV cache by 93.3% and boosts maximum generation throughput by 5.76 times compared with DeepSeek 67B, at 236B total and 21B activated parameters. Its full method adds decoupled RoPE and per-head latent ranks; chapter 14 keeps the low-rank path only.
- Mehta, Dandekar, Dandekar and Panat (2025), "Latent Multi-Head Attention for Small Language Models", https://arxiv.org/abs/2506.09342. Trains 30M-parameter GPT models on 100,000 synthetic stories and reports that MLA with RoPE at half-rank latent dimensions cuts KV-cache memory by 45% with a 0.3% validation-loss increase. The paper also finds RoPE is crucial for MLA at small scale: without it, MLA underperforms vanilla attention by 3-5%, while with it MLA surpasses vanilla by 2%.

The figure below is redrawn after Figure 3 of DeepSeek-AI (2024), simplified to the chapter's teaching form: no decoupled RoPE, no per-head ranks, and learned absolute position embeddings kept from chapter 04. It shows the 128-wide hidden state going through `kv_down` to a 64-number `c_KV` cache and back through `k_up` and `v_up` to per-head keys and values, beside the chapter 04 path that caches 256 numbers per token per layer. At 512 tokens and 8 layers that is 262,144 numbers (1 MB in float32) against 1,048,576 (4 MB); the measured run has 14,499,409 parameters and 0.9136 BPB against the 0.8665 baseline.

**Paper figure:** [open the figure](../diagrams/ch14_mla_paper.html)
