# Chapter 10: ALiBi

**Diagram:** [open the figure](../diagrams/ch10_alibi.html)

## First principles

Tokens arrive as integers with no order. Token embeddings map each id to a
128-number vector, and attention mixes vectors across positions. A dot product
of query and key does not know where either token sits, so without position
information attention cannot see token order. Chapter 04 adds a learned
position table of shape (512, 128), 65,536 parameters, to the input
embeddings. Each slot has its own vector, and the table stops at 512.

Attention scores are raw values before softmax:
`q @ k^T / sqrt(head_dim)`, masked so future keys get `-inf`. Softmax turns
each row into weights that sum to 1. Adding the same constant to every score
in a row does not change the weights; adding a different amount per key does.
So position can be injected as a bias on scores instead of on input vectors.
Can a fixed, non-learned distance penalty replace the learned table?

## The idea

ALiBi (Press et al. 2022, "Train Short, Test Long") removes the learned
position table and adds a fixed score bias:

    bias[i, j] = -m_h * (i - j)   for j <= i

Here i is the query position, j is the key position, and `m_h` is a per-head
slope. With `n_head = 8`, `m_h = 2^-(h + 1)` for h = 0..7: from 0.5 (head 0)
down to 0.00390625 (head 7). Because the bias depends only on `i - j`, not
absolute indices, the same rule can be built for a longer window. Parameters
drop by 65,536 to 14,499,409.

## Step by step

Take query i = 5 and key j = 3, distance 2. Head 0 (slope 0.5) adds -1.0;
head 7 (slope 0.00390625) adds about -0.0078. At distance 10, head 0 adds -5.0
and head 7 adds -0.039. Scores are adjusted before the causal mask and
softmax; future keys j > i get `-inf`, so their bias never matters.

```
for each head h:
    m = 2^(-(8 / n_head) * (h + 1))
    for query i in 0..T-1:
        for key j in 0..i:
            score[h, i, j] = q[h, i] . k[h, j] / sqrt(head_dim)
                              - m * (i - j)
        weights[h, i, :] = softmax(score[h, i, :i+1])
```

Positions enter nowhere else: only the token embedding is left (line 139).

## What changed in the code

In `smalllm/chapters/ch10_alibi/model.py`:

- `alibi_slopes` (lines 25-28) returns the 8 slopes
  `2 ** (-(8 / n_head) * (h + 1))`.
- `alibi_bias` of shape (1, 8, 512, 512) is built at lines 58-69 and
  registered at lines 65-69.
- Line 78 adds it to the scores:
  `wei = wei + self.alibi_bias[:, :, :T, :T]`, before the tril mask and
  softmax.
- The learned position table is deleted; line 139 is just
  `x = self.token_embedding(idx)`.

The recorded run came from a bug here. `distance[i, j] = i - j`, so the causal
side j <= i has distance >= 0. The recorded source ran
`bias.masked_fill(distance > 0, 0.0)`, zeroing the causal side and keeping
nonzero values only for future keys, which the tril mask overwrites with
`-inf`. Every visible score got bias 0, so the run is chapter 04 without
position embeddings. The current file at line 64 masks `distance < 0` instead;
a corrected run is pending.

## Result

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.8837 |
| Uniform BPB | 3.837 |
| Wall time (s) | 648.6 |
| Train tokens/s | 30829.4 |
| Device | Tesla T4 |

0.8837 is 0.0172 above chapter 04's 0.8665, at 14,499,409 parameters (the
position table's 65,536 weights are gone). The gap exceeds seed noise
(chapter 04's three-seed standard deviation is 0.0008). Wall time rose from
556.0 s to 648.6 s and throughput fell from 35962.8 to 30829.4 tokens/s; each
layer holds an 8 MiB float32 bias buffer. Because of the recorded mask bug,
this number does not measure ALiBi: it measures chapter 04 with no position
information. A corrected model and re-measurement are pending; compare the new
BPB against 0.8665 and chapter 09's 0.7999 then.

## Run it

```sh
python -m smalllm.core.train --chapter ch10_alibi --seed 1 --device cuda
```

## What to notice

The intended rule has no learned position parameters and is relative by
construction. A penalty on `i - j` can be built for any window length, the
"Train Short, Test Long" claim. This code builds for `context_size = 512` and
rejects longer input, so extrapolation is not tested here.

The recorded 0.8837 came from the mask bug; read that row as chapter 04 minus
position embeddings, not as an ALiBi result.

Do not restore the old mask: it should keep the causal side (distance >= 0)
and zero the future side.

## Paper

- Press, Smith and Lewis (2022), "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation", https://arxiv.org/abs/2108.12409. Introduces ALiBi: no positional embedding is added at the input; instead each attention head adds a fixed slope times the query-key distance to its scores. The paper reports a 1.3B model trained on 1,024-token inputs extrapolating to 2,048 tokens with the same perplexity as a sinusoidal model trained at 2,048, while training 11% faster and using 11% less memory. Its 8-head slopes 1/2, 1/4, ..., 1/256 are the slopes `alibi_slopes` returns in `smalllm/chapters/ch10_alibi/model.py`, and its bias matrix is added before the softmax.

The figure below is redrawn after Figure 3 of Press et al. (2022). It shows the causal bias matrix for head 0 (slope 0.5, local) and head 7 (slope 0.00390625, far): at distance 5, head 0 subtracts 2.50 while head 7 subtracts 0.0195. In the code, `alibi_bias` holds these values for 8 heads and is added to `q @ k^T / sqrt(16)` before the causal mask and softmax. The recorded 0.8837 row is invalid because of the mask bug described above and is pending a rerun, so no ALiBi BPB is claimed here.

**Paper figure:** [open the figure](../diagrams/ch10_alibi_paper.html)
