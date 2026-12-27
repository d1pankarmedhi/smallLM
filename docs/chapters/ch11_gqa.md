# Chapter 11: Grouped-query attention (GQA)

**Diagram:** [open the figure](../diagrams/ch11_gqa.html)

## First principles

Multi-head attention in chapter 04 runs 8 heads in parallel on the 128-wide
vector. Each head has its own query, key and value projection of width 16
(128 / 8). Scores are `q @ k^T / sqrt(16)`, future positions are masked to
`-inf`, softmax turns each row into weights that sum to 1, and the weights mix
the values. Each head has its own weights: q, k and v map 128 to 128, 49,152
weights per block, plus the output projection.

At generation time, a decoder stores the keys and values of earlier tokens so
it does not recompute them. That storage is the KV cache. With 8 key/value
heads of width 16, each token adds 128 K numbers and 128 V numbers per layer,
256 numbers per layer. The cache grows with context length and is often the
memory limit for long prompts and large batches. The obvious fix is fewer
heads, but cutting query heads also cuts capacity. The question the obvious
fix misses is whether the key and value heads must match the query-head count.

## The idea

Keep all 8 query heads and use only 2 key/value heads, each shared by a group
of 4 query heads: `n_head = 8`, `n_kv_head = 2`. The query projection still
outputs 128 values, but the key and value projections output only
`2 * 16 = 32` values each (lines 58-59). Before the score product, each KV
head is repeated 4 times so the tensor looks like 8 heads and the attention
math is unchanged. At inference only the 2 real KV heads are cached: 32 K and
32 V numbers per layer per token, 64 instead of 256, a factor of 4. This is
grouped-query attention (Ainslie et al. 2023); `n_kv_head = 1` is multi-query
attention.

## Step by step

Input x has shape (B, T, 128), for example B = 16 and T = 512.

```
q = q_proj(x) -> (B, T, 128) -> view (B, T, 8, 16) -> transpose (B, 8, T, 16)
k = k_proj(x) -> (B, T, 32)  -> view (B, T, 2, 16) -> transpose (B, 2, T, 16)
v = v_proj(x) -> (B, T, 32)  -> view (B, T, 2, 16) -> transpose (B, 2, T, 16)
repeats = 8 // 2 = 4
k = k.repeat_interleave(4, dim=1)  -> (B, 8, T, 16), k0,k0,k0,k0,k1,k1,k1,k1
v = v.repeat_interleave(4, dim=1)  -> (B, 8, T, 16)
scores = q @ k.transpose(-2, -1) / sqrt(16)   -> (B, 8, T, T)
```

Query heads 0 to 3 read key/value head 0; query heads 4 to 7 read key/value
head 1. After the repeat, the mask, softmax, value product and output
projection match chapter 04.

## What changed in the code

In `smalllm/chapters/ch11_gqa/model.py`:

- `Config` adds `n_kv_head = 2` at line 41; `n_head` stays 8 (line 40).
- `__init__` asserts `n_head % n_kv_head == 0` (line 50) and uses the smaller
  width in `k_proj` and `v_proj` (lines 58-59). `q_proj`, `out_proj`, the mask
  buffer and dropout are unchanged.
- `forward` views k and v with `n_kv_head` heads at lines 72-73, then repeats
  them at lines 77-79.
- `LanguageModel` is chapter 04 with the learned position table, pre-norm
  blocks, manual attention and a 4x ReLU MLP.

Each block loses 12,288 weights in `k_proj` and 12,288 in `v_proj`, 24,576 per
block. Over 8 blocks that is 196,608 fewer, giving 14,368,337 rather than
14,564,945.

## Result

| Field | Value |
|---|---|
| Params | 14368337 |
| Val BPB | 0.8826 |
| Uniform BPB | 3.837 |
| Wall time (s) | 553.8 |
| Train tokens/s | 36106.4 |
| Device | Tesla T4 |

0.8826 is 0.0161 above chapter 04's 0.8665, at 14,368,337 parameters, 196,608
fewer. The gap is well above seed noise (chapter 04's three-seed standard
deviation is 0.0008), so sharing key/value heads costs quality here. Wall
time is essentially unchanged, 553.8 s against 556.0 s, and throughput is
36106.4 against 35962.8 tokens/s. This chapter measures training BPB, not
generation speed, so the KV cache saving is not in the table. A decode
benchmark at long context showing no memory or speed benefit would change the
reader's view.

## Run it

```sh
python -m smalllm.core.train --chapter ch11_gqa --seed 1 --device cuda
```

## What to notice

The repeat is a forward-pass detail, not saved state; only the `n_kv_head`
real heads would be cached. The code here has no cache, so the repeat just
lines up the math.

The parameter saving is real but small, 196,608 weights. The point of GQA in
larger models is the cache: with 2 KV heads out of 8, every layer stores a
quarter of the keys and values. The ratio `n_head / n_kv_head` sets the
multiplier.

Quality moves the other way. 0.8826 is worse than 0.8665 on this run, so four
query heads sharing one KV head is a real constraint. A middle setting such as
`n_kv_head = 4` is the usual place to look for a better point; this chapter
tests only 2.

## Paper

- Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", https://arxiv.org/abs/2305.13245. Introduces grouped-query attention, which keeps more than one and fewer than `n_head` key/value heads, and an uptraining recipe that converts multi-head checkpoints using 5% of the original pre-training compute. The paper reports that uptrained GQA achieves quality close to multi-head attention with speed comparable to multi-query attention.
- Shazeer (2019), "Fast Transformer Decoding: One Write-Head is All You Need", https://arxiv.org/abs/1911.02150. Introduces multi-query attention, where all query heads share one key and value head, cutting the key/value tensors and memory bandwidth in incremental decoding with only minor quality degradation. GQA interpolates between this and multi-head attention.

The figure below is redrawn after Figure 2 of Ainslie et al. (2023) for 8 query heads. It compares 8, 1 and 2 key/value heads and the corresponding 256, 32 and 64 cached numbers per token per layer. Chapter 11 uses 2 key/value heads of width 16, so `k_proj` and `v_proj` output 32 values each and `repeat_interleave(4, dim=1)` spreads each KV head over four query heads; the measured run has 14,368,337 parameters and 0.8826 BPB. The chapter trains without a cache, so those cache counts are arithmetic per layer per token, not measured runtime.

**Paper figure:** [open the figure](../diagrams/ch11_gqa_paper.html)
