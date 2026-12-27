# Chapter 09: Rotary position embeddings (RoPE)

**Diagram:** [open the figure](../diagrams/ch09_rope.html)

## First principles

Tokens arrive as integers with no order. The embedding table gives a token id
the same 128-number vector wherever it appears, and the dot products in
attention do not know positions. Without a position signal the model sees a
bag of tokens: "dog bites man" and "man bites dog" have the same multiset.

Chapter 04 adds a learned position table of shape (512, 128), 65,536
parameters, one 128-number vector per slot, added to each token vector. Slot
100 has its own vector, the model has no direct notion of distance, and
position 512 does not exist. Inside attention, each of 8 heads works on 16
numbers (128 / 8), and the dot product `q . k` needs to know how far apart two
tokens are.

## The idea

RoPE (Su et al. 2021, "RoFormer") rotates queries and keys inside each head.
Treat each adjacent pair of the 16 channels as a 2D point. For pair j and
position t, rotate that point by `theta = t * 10000^(-j/8)`. The dot product
of two rotated vectors depends only on the angle difference, so it depends on
the distance between tokens rather than their absolute slots. Values are not
rotated. There is no learned position table: cos and sin come from a fixed
formula and are stored as non-persistent buffers. That removes 65,536
parameters against chapter 04.

## Step by step

A head has `head_dim = 16`, so 8 adjacent pairs. The frequency for pair j is
`10000^(-j/8)`: 1.0, 0.316, 0.1, 0.032, 0.01, 0.0032, 0.001, 0.00032. Pair 0
rotates fastest; pair 7 barely at all.

```
for t in 0..T-1:
    for j in 0..7:
        theta = t * 10000^(-j/8)
        (q[2j], q[2j+1]) = rotate(q[2j], q[2j+1], theta)
        (k[2j], k[2j+1]) = rotate(k[2j], k[2j+1], theta)
        # rotate(a, b, theta) = (a*cos - b*sin, b*cos + a*sin)
# v is left unchanged
```

The code applies this with `x * cos + rotate_half(x) * sin`, where
`rotate_half` maps `(x0, x1, x2, x3)` to `(-x1, x0, -x3, x2)`. That repeats
the pair rotation down the channel list.

A concrete case: the unit vector (1, 0) for pair 0 at position 0 stays (1, 0).
At position 1 it becomes `(cos 1, sin 1) = (0.540, 0.841)`. A key at position
0 stays (1, 0), so that pair contributes 0.540 to the query-key dot product
instead of 1.0. The result therefore depends on distance `m - n`. Causal
masking still blocks future keys.

## What changed in the code

In `smalllm/chapters/ch09_rope/model.py`:

- `build_rope_tables` (lines 38-49) returns cos and sin tables of shape
  (512, 8), one angle per pair per position.
- `rotate_half` (lines 51-55) produces the sign-flipped channel swap.
- `apply_rope` (lines 80-88) computes `x * cos + rotate_half(x) * sin` for a
  (B, 8, T, 16) tensor and runs on q and k at lines 97-98.
- The tables are non-persistent buffers (lines 77-78): not parameters, and not
  in the state dict.
- In `LanguageModel.forward`, the position table and its addition are gone:
  line 161 is just `x = self.token_embedding(idx)`.

`Config` is unchanged: vocab 50257, context 512, `n_embd = 128`, `n_head = 8`,
`n_layer = 8`.

## Result

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.7999 |
| Uniform BPB | 3.837 |
| Wall time (s) | 566.7 |
| Train tokens/s | 35284.8 |
| Device | Tesla T4 |

0.7999 is 0.0666 below chapter 04's 0.8665, the largest single-change gain up
to this chapter, with 14,499,409 parameters, 65,536 fewer than chapter 04.
The gap is far outside seed noise (chapter 04's three-seed standard deviation
is 0.0008). Wall time rose to 566.7 s from 556.0 s and throughput slipped to
35284.8 from 35962.8 tokens/s, so rotation costs a little compute. The gain
shrinking on more seeds, or a learned table with a relative bias matching it
at a longer context, would change the reader's view; this run only evaluates
512 tokens.

## Run it

```sh
python -m smalllm.core.train --chapter ch09_rope --seed 1 --device cuda
```

## What to notice

Position now enters at every attention layer, not once at the input; the same
vector can be rotated differently in every block.

Only q and k are rotated; values are left alone. Rotating v would change the
averaged vectors without changing which positions attend to which. Rotation
preserves length (`cos^2 + sin^2 = 1`), so attention scores keep their scale.

The tables cover 512 positions because that is `context_size`, and the model
raises a `ValueError` for longer input (line 159). Going past 512 would need
larger tables; the formula allows it, but this chapter does not measure it.

## Paper

Su, Lu, Pan, Murtadha, Wen and Liu (2021), "RoFormer: Enhanced Transformer
with Rotary Position Embedding", https://arxiv.org/abs/2104.09864, proposes
RoPE, which encodes absolute position with a rotation matrix and incorporates
an explicit relative position dependency into self-attention. It sets theta_i =
10000^(-2i/d), reports a long-term decay property where the inner product
weakens as relative distance grows, and evaluates RoFormer on long text
classification tasks. The chapter code uses the same base 10000 with
head_dim = 16, giving 8 adjacent pairs per head and exponent -j/8 for pair j.

**Paper figure:** [open the figure](../diagrams/ch09_rope_paper.html)

The figure adapts Figure 1 of Su et al. (2021): each adjacent channel pair
(a, b) of q and k is treated as a 2D point and rotated by t * 10000^(-j/8), and
because a rotation composes, the dot product q_t . k_s depends only on (t - s).
The chapter code builds the cos and sin tables in `build_rope_tables` (lines
38-49), applies the rotation to q and k only at lines 97-98, and removes the
65,536-parameter position table, leaving 14,499,409 parameters and 0.7999 BPB.
