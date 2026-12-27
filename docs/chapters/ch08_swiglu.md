# Chapter 08: SwiGLU

**Diagram:** [open the figure](../diagrams/ch08_swiglu.html)

## First principles

A transformer block has two parts: attention mixes information across
positions, and a feed-forward network (MLP) transforms each position on its
own. A position is a 128-number vector. A linear layer multiplies it by a
learned weight matrix and adds a bias; those weights are parameters. Chapter
04's MLP has two linear layers with a ReLU between them: 128 inputs to 512
hidden features (`4 * 128`), ReLU sets negatives to 0, and a second layer maps
512 back to 128. `ReLU(x) = max(0, x)`, so every hidden feature has the same
fixed threshold at 0.

A feature that should be strong only when another feature is present cannot
express that with ReLU alone: each hidden unit takes a weighted sum and either
fires or does not. A gate multiplies a feature by a value computed from the
input, so the multiplier can change per token. The gate adds weights, so the
comparison must hold parameters fixed.

## The idea

Replace the 4x ReLU MLP with SwiGLU (Shazeer 2020, "GLU Variants Improve
Transformer"): three bias-free projections named gate, up and down, with
hidden vector `silu(gate(x)) * up(x)`. `SiLU(z) = z * sigmoid(z)` is smooth
and small for large negative z, so the gate branch scales how much of each
up-branch feature passes. To match parameters, the ReLU MLP uses
`2 * 128 * 512 = 131,072` weights. SwiGLU uses `3 * 128 * h`, so
`h = 8 * 128 / 3 = 341.33`, rounded up to a multiple of 8: `h = 344`, with
132,096 weights. That is 3,072 more across 8 blocks, close enough to call
matched.

## Step by step

For one position's 128-number vector x:

```
gate_out = silu(x @ W_gate^T)     # 128 -> 344, bias free
up_out   = x @ W_up^T             # 128 -> 344, bias free
hidden   = gate_out * up_out      # elementwise product, 344 values
out      = hidden @ W_down^T      # 344 -> 128, bias free
```

Suppose one gate unit outputs 0.5 and the matching up unit outputs 2.0.
`silu(0.5) = 0.5 * sigmoid(0.5) = 0.311`, so the product is 0.622, which the
down projection receives. A ReLU unit passes `max(0, z)` with no second
input-dependent factor.

Batch and sequence dimensions do not change the recipe: (B, T, 128) becomes
(B, T, 344) after gate and up, stays (B, T, 344) after the product, and
returns to (B, T, 128) after down. Dropout follows the down projection at line
89.

## What changed in the code

In `smalllm/chapters/ch08_swiglu/model.py`:

- `swiglu_hidden` (lines 30-33) computes `round_up_8(8 * n_embd / 3)`, giving
  344 at `n_embd = 128`.
- `SwiGLU` (lines 79-89) replaces `MLP`. The three bias-free projections are
  at lines 83-85, and line 89 computes
  `self.down(F.silu(self.gate(x)) * self.up(x))`.
- The block uses it at line 98: `self.mlp = SwiGLU(cfg)`.
- Config is unchanged: vocab 50257, context 512, `n_embd = 128`, `n_head = 8`,
  `n_layer = 8`.

Attention still uses the chapter 04 manual form, with the learned position
table and the tril mask.

## Result

| Field | Value |
|---|---|
| Params | 14568017 |
| Val BPB | 0.8379 |
| Uniform BPB | 3.837 |
| Wall time (s) | 562.2 |
| Train tokens/s | 35567.3 |
| Device | Tesla T4 |

Val BPB is 0.8379, 0.0286 below chapter 04's 0.8665, at 14,568,017 parameters
against 14,564,945, a difference of 3,072. The gap is far larger than chapter
04's seed standard deviation of 0.0008, so it is not seed noise. Wall time
rose slightly, from 556.0 s to 562.2 s, and throughput fell from 35962.8 to
35567.3 tokens/s, so the gain is quality, not speed. The reader's view should
change if the gap did not reproduce on more seeds, or if a ReLU MLP at the
same 132,096-weight budget matched it.

## Run it

```sh
python -m smalllm.core.train --chapter ch08_swiglu --seed 1 --device cuda
```

## What to notice

The parameter match is easy to get wrong. SwiGLU has three matrices, not two,
so the hidden width is 344 rather than 512. Keeping 512 would raise parameters
by roughly 50 percent and make the comparison meaningless.

All three projections are bias-free (lines 83-85), following the Llama
convention, while the baseline MLP had biases. The match is approximate: 3,072
extra weights over 8 blocks. SwiGLU is still a position-wise MLP; only the
activation and matrix count change. LLaMA uses the same gated MLP, and it is
one of the changes stacked in chapter 15.

The gate is not a binary switch. SiLU is smooth and gate values are
continuous, so the model learns graded multipliers.

## Paper

Shazeer (2020), "GLU Variants Improve Transformer",
https://arxiv.org/abs/2002.05202, tests gated linear unit variants in the
Transformer feed-forward sublayer with all models matched for parameters and
computation. On the segment-filling task, the heldout log-perplexity at 65,536
steps is 1.997 (0.005) for ReLU and 1.944 (0.010) for SwiGLU, and 1.677 versus
1.636 at 524,288 steps. The gated linear unit itself comes from Dauphin, Fan,
Auli and Grangier (2017), "Language Modeling with Gated Convolutional
Networks", https://arxiv.org/abs/1612.08083, which introduces the component-wise
product of two linear projections, one passed through a sigmoid, and reports
state-of-the-art results on WikiText-103.

**Paper figure:** [open the figure](../diagrams/ch08_swiglu_paper.html)

The figure shows the three bias-free projections used in this chapter: gate and
up map x from 128 to 344, SiLU scales the gate branch, their product goes
through down back to 128, and no projection has a bias. The weights are
3 * 128 * 344 = 132,096 against 2 * 128 * 512 = 131,072 for the ReLU MLP, 3,072
more across 8 blocks; the chapter measures 0.8379 BPB with 14,568,017
parameters.
