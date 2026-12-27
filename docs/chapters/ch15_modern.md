# Chapter 15: The modern tiny stack

**Diagram:** [open the figure](../diagrams/ch15_modern.html)

## First principles

Chapter 04 is a plain decoder-only transformer: 8 blocks, width 128, 8
attention heads of 16 numbers each, a 4x ReLU MLP with hidden width 512,
LayerNorm before each sublayer, learned position embeddings for 512 positions,
and an untied output head with bias. A token id looks up a 128-number vector;
each block mixes positions with attention and transforms each one with the
MLP; the final LayerNorm and head produce 50,257 logits. Total: 14,564,945
parameters.

Six earlier chapters changed one piece each: tying embedding and head (05),
RMSNorm (06), fused attention (07), SwiGLU (08), RoPE (09), and grouped-query
attention (11). Their single-change scores were 0.8571, 0.8681, 0.8652,
0.8379, 0.7999 and 0.8826 against the 0.8665 baseline. Single-change tests hide
interactions: two changes can share the same job, or one can remove parameters
another affects.

## The idea

One model, six changes, no new ones. `smalllm/chapters/ch15_modern/model.py`
is chapter 04 with the six winning pieces from chapters 05 to 11, the
LLaMA-style tiny model. The goal is composition: if the changes are
independent, the stacked model should beat the baseline by more than any
single change, at fewer parameters. Its delta against chapter 04 is meant to
be the sum of those six chapters with nothing added on top.

## Step by step

1. Embed: `token_embedding(idx)`, shape `(B, T, 128)`. No position table;
   position enters inside attention.
2. Each of 8 blocks applies RMSNorm then attention: `q_proj` gives
   `(B, 8, T, 16)`; `k_proj` and `v_proj` give `(B, 2, T, 16)` because
   `n_kv_head = 2`. Rotate `q` and `k` with RoPE, repeat each key/value head 4
   times to `(B, 8, T, 16)`, and call
   `F.scaled_dot_product_attention(q, k, v, dropout_p, is_causal=True)`.
   Project back and add to the stream.
3. Apply RMSNorm and SwiGLU: `down(silu(gate(h)) * up(h))`, where `h` has width
   `swiglu_hidden(128) = 344`. Add to the stream.
4. Apply final RMSNorm and the tied head, which has no bias. Logits have shape
   `(B, T, 50257)`.

```
h  = x
q  = rope(q_proj(h))                  # (B, 8, T, 16)
k  = rope(k_proj(h))                  # (B, 2, T, 16)
k, v = repeat(k, 4), repeat(v, 4)     # (B, 8, T, 16)
x  = x + out_proj(sdpa(q, k, v, is_causal=True))
m  = rmsnorm(x)
x  = x + down(silu(gate(m)) * up(m))  # hidden width 344
```

## What changed in the code

All in `smalllm/chapters/ch15_modern/model.py`. Tied head:
`lm_head.weight = token_embedding.weight`, line 205, with no bias.
RMSNorm: lines 78-93. SDPA with `is_causal=True`: attention class lines
96-161, call at lines 156-158. SwiGLU: `swiglu_hidden` lines 41-45, module
lines 164-174, width 344. RoPE: lines 47-64, applied at lines 146-147. GQA:
`n_kv_head = 2` at line 73, smaller `k_proj` and `v_proj` at lines 108-109.
Parameters fall from 14,564,945 to 7,820,544. Tying saves 6,483,153 of the
6,744,401; GQA removes 196,608, RoPE 65,536, RMSNorm 2,176, and SwiGLU adds
3,072 (384 per layer).

## Result

| Field | Value |
|---|---|
| Params | 7820544 |
| Val BPB | 0.7926 |
| Uniform BPB | 3.837 |
| Wall time (s) | 327.8 |
| Train tokens/s | 60996.7 |
| Device | Tesla T4 |

0.7926 is 0.0739 below the 0.8665 baseline with 7,820,544 parameters against
14,564,945, and finishes in 327.8 s against 556.0 s (60,996.7 tokens/s against
35,962.8). It beats the best single change, RoPE's 0.7999, at half the
parameters. The single-change deltas sum to -0.0882, predicting 0.7783, so the
stack lands 0.0143 above that sum: the pieces interact rather than add. What
should change the reader's mind: other seeds, or a larger width or longer
budget.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch15_modern
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch15_modern --seed 1 --device cuda`.

## What to notice

Most of the reduction is tying: removing one 50,257 x 128 matrix
plus the head bias saves 6,483,153 parameters, 96% of the drop. GQA, RoPE and
RMSNorm save much less, SwiGLU costs a little.

The 344 width comes from `swiglu_hidden`: `round_up_8(8 * n_embd / 3)`, so
`8 * 128 / 3 = 341.33` rounds up to 344. That matches SwiGLU's parameter count
to the 4x ReLU MLP's, so the 0.0286 gain in chapter 08 is not just extra
parameters. RMSNorm alone scored 0.8681, about two seed std from baseline, so
it is close to neutral.

GQA and RoPE share tensors: RoPE rotates `q` (8 heads) and `k` (2 heads) with
the same angles, then `k` is repeated 4 times before attention. The KV cache
is 4x smaller, and the learned position table is gone.

## Paper

Touvron et al. (2023), "LLaMA: Open and Efficient Foundation Language
Models", https://arxiv.org/abs/2302.13971. LLaMA uses pre-normalization with
RMSNorm, SwiGLU activations, and rotary position embeddings (RoPE), the
architecture this chapter scales down to 8 blocks of width 128. Llama 2
(Touvron et al. 2023, https://arxiv.org/abs/2307.09288) adds grouped-query
attention to the larger models.

The six single-change pieces come from these papers:

- Press and Wolf (2017), "Using the Output Embedding to Improve Language
  Models", https://arxiv.org/abs/1608.05859: tying the input embedding and
  output classifier weights, here `lm_head.weight = token_embedding.weight`.
- Zhang and Sennrich (2019), "Root Mean Square Layer Normalization",
  https://arxiv.org/abs/1910.07467: RMSNorm drops mean centering and bias.
- Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact
  Attention with IO-Awareness", https://arxiv.org/abs/2205.14135: tiled exact
  attention behind PyTorch's `scaled_dot_product_attention`, called here with
  `is_causal=True`.
- Shazeer (2020), "GLU Variants Improve Transformer",
  https://arxiv.org/abs/2002.05202: SwiGLU replaces the ReLU MLP with
  `silu(gate(x)) * up(x)` and a down projection, width 344 here.
- Su et al. (2021), "RoFormer: Enhanced Transformer with Rotary Position
  Embedding", https://arxiv.org/abs/2104.09864: RoPE rotates q and k by
  position and removes the learned position table.
- Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer
  Models from Multi-Head Checkpoints", https://arxiv.org/abs/2305.13245:
  grouped-query attention shares 2 KV heads among 8 query heads.

**Paper figure:** [open the figure](../diagrams/ch15_modern_paper.html)

The figure shows the composition rather than another layer list: the six
source changes from chapters 05 to 11 all feed one combined block. The
measured run is 7,820,544 parameters, 0.7926 BPB, 327.8 s, and 60,997
tokens/s on the Tesla T4.
