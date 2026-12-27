# Chapter 07: Fused scaled dot-product attention

**Diagram:** [open the figure](../diagrams/ch07_sdpa.html)

## First principles

A token is one integer from the vocabulary (50,257 entries), and an
embedding maps it to 128 numbers. Attention lets each position read from
earlier positions. Each of 8 heads projects the 128-number vector into a
query, key and value of width 16 (128 / 8). A score is the dot product of a
query with a key, divided by `sqrt(16) = 4`. A causal mask sets scores for
future keys to `-inf`, and softmax turns the rest into weights that sum to 1:
`exp(score)` divided by the sum over visible keys. The output is the weighted
sum of the values. The raw scores are attention logits; cross-entropy turns
the final 50,257 outputs into loss, and gradients are its derivatives.

Chapter 04 writes every step by hand. At batch 16, 8 heads and context 512,
one layer's score tensor has shape (16, 8, 512, 512): 33,554,432 numbers, 64
MiB in half precision. At batch 32 it is 128 MiB per layer, about 1 GiB
across 8 layers. The tensor is saved for backward, and each element is read
and written several times across mask, softmax and the value product. The
arithmetic is small; the memory traffic is large.

## The idea

Keep the math and stop writing the matrix to memory. A fused kernel splits
queries and keys into tiles, keeps each tile's scores on chip, and uses online
softmax (a running max and running sum) to compute the output without storing
the full T x T matrix. PyTorch exposes this as `F.scaled_dot_product_attention`;
on supported devices it dispatches to a fused kernel such as FlashAttention
(Dao et al. 2022). The same call applies the causal mask when `is_causal=True`.

## Step by step

Take T = 4 and one head. For query position 2, scaled scores against keys
0..3 might be 1.0, 2.0, 3.0, 0.5. The mask sets the future score to `-inf`.
Subtract the max (3.0), exponentiate and normalize: `exp(-2) = 0.135`,
`exp(-1) = 0.368`, `exp(0) = 1`, `exp(-inf) = 0`; sum 1.503, weights 0.090,
0.245, 0.665 and 0. The output row is `0.090*v0 + 0.245*v1 + 0.665*v2`.

The fused kernel produces the same rows in blocks:

```
for each block of query rows i:
    running_max = -inf, running_sum = 0, acc = 0
    for each block of keys j with j <= i:
        S = Q_i @ K_j^T / sqrt(head_dim)
        S = mask future entries to -inf
        new_max = max(running_max, row_max(S))
        acc = acc * exp(running_max - new_max)
              + exp(S - new_max) @ V_j
        running_sum = running_sum * exp(running_max - new_max)
              + row_sum(exp(S - new_max))
        running_max = new_max
    out_i = acc / running_sum
```

Mask, softmax and value mix are unchanged; only storage changes.

## What changed in the code

In `smalllm/chapters/ch07_sdpa/model.py`, the score matrix, mask, softmax and
value mix become one call at lines 64-67:

    dropout_p = self.dropout if self.training else 0.0
    out = F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=True
    )

The `tril` mask buffer is deleted because `is_causal=True` builds the mask
inside the kernel. Parameter names and shapes are unchanged, so a chapter 04
state dict loads straight into this model.

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8652 |
| Uniform BPB | 3.837 |
| Wall time (s) | 315.8 |
| Train tokens/s | 63324.7 |
| Device | Tesla T4 |

The val BPB of 0.8652 is 0.0013 below chapter 04's 0.8665, under 0.002 and
inside seed noise (chapter 04's three seeds had a standard deviation of
0.0008). The math did not change, so this is expected. Wall time fell from
556.0 s to 315.8 s and throughput rose from 35962.8 to 63324.7 tokens/s, a
factor of 1.76. The loss moving beyond seed noise, or the timing gain
disappearing at another batch or context size, would change the reader's
view. The omitted matrix is largest at batch 32 and context 512.

## Run it

```sh
python -m smalllm.core.train --chapter ch07_sdpa --seed 1 --device cuda
```

## What to notice

The kernel changes how attention is computed, not what attention means.
Parameter count, state dict keys and the loss target match chapter 04, so any
quality claim here is noise.

`is_causal=True` assumes a top-left causal mask, which fits positions that
start at 0. It adds no position information; positions still come from the
learned table at line 126. Line 64 sets `dropout_p` to 0 in eval mode because
the fused call rejects nonzero dropout there.

The gain depends on shape and hardware: a fused kernel needs a supported
dtype and enough work per tile, and at small T overhead can outweigh saved
memory. The measured 1.76x is for a Tesla T4 at batch 16, context 512, half
precision.

## Paper

Dao, Fu, Ermon, Rudra and Re (2022), "FlashAttention: Fast and
Memory-Efficient Exact Attention with IO-Awareness",
https://arxiv.org/abs/2205.14135, introduced an exact attention algorithm that
tiles queries, keys and values into blocks loaded into on-chip SRAM, so the
N x N attention matrix is never materialized in GPU high-bandwidth memory. It
reports fewer HBM accesses, a 15% end-to-end wall-clock speedup on BERT-large
at sequence length 512, a 3x speedup on GPT-2 at sequence length 1K, and
validation curves that match standard attention. Milakov and Gimelshein (2018),
"Online normalizer calculation for softmax", https://arxiv.org/abs/1805.02867,
showed how to compute softmax in one pass by carrying a running maximum and
running sum, and report up to 1.3x speedup for softmax. The PyTorch scaled
dot-product attention tutorial,
https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html,
documents the `F.scaled_dot_product_attention` interface used here.

**Paper figure:** [open the figure](../diagrams/ch07_sdpa_paper.html)

The figure, adapted from Figure 1 of Dao et al. (2022), shows one iteration of
the tiled loop: a Q block and a K, V block produce a score tile on chip, online
softmax updates the running max m and sum l, and the output accumulator is
rescaled, so the T x T matrix is never stored. That is the mechanism behind the
single `F.scaled_dot_product_attention` call at lines 65-67 with
`is_causal=True`; the chapter keeps 14,564,945 parameters and 0.8652 BPB while
throughput rises from 35,963 to 63,325 tokens/s.
