# Chapter 03: Single-head causal attention

**Diagram:** [open the figure](../diagrams/ch03_attention.html)

## First principles

Chapter 02's MLP reads a fixed 64-token window: every slot has weights in
`fc1`. Attention keeps history variable. Each position is projected into a
query, key, and value. For position i, query `q_i` (length 128) is dotted with
key `k_j` of every earlier position j <= i, scaled by `1 / sqrt(128)`, and
softmaxed so weights over j sum to 1. The output is the weighted sum of value
vectors `v_j`. Weights depend on the tokens, so the same slot reads different
places on different inputs.

Causal means position i cannot see position j > i. The code masks those
scores to `-inf` with `tril` before softmax, so their weights are zero;
predicting token i+1 sees only tokens 0 through i. The model stays plain on
purpose: one head, no residual path, no LayerNorm, no feed-forward block.
Shape `(B, T, 128)` runs through one attention mix to logits `(B, T, 50257)`.
It has 12,998,097 parameters, with `context_size = 128` and
`vocab_size = 50257`. The idea comes from the attention mechanism of Bahdanau
et al. (2015) and the transformer of Vaswani et al. (2017).

## The idea

Replace the concatenated window with one attention mix per position. Each
position forms a query, compares it with earlier keys, and takes a weighted
sum of their values. Because weights come from token vectors rather than slot
indices, the model chooses what to read. This chapter isolates attention;
chapter 04 adds the rest of the transformer.

## Step by step

Use `B = 2`, `T = 8`, and width `C = 128`.

1. Look up 8 token ids per row in `token_embedding` (50,257 x 128) and add a
   learned `position_embedding` for positions 0 to 7, giving `x` of shape
   `(2, 8, 128)`.
2. Project `x` three ways: `q = q_proj(x)`, `k = k_proj(x)`, `v = v_proj(x)`.
   With one head, each has shape `(2, 8, 128)`.
3. Compute scores `q @ k^T / sqrt(128)`, shape `(2, 8, 8)`. Entry `(i, j)` is
   the raw relevance of position j to position i.
4. Fill entries with j > i with `-inf` using `tril[:T, :T]`, then take
   softmax over the last axis; row i sums to 1 over j <= i.
5. Mix values: `out = weights @ v` of shape `(2, 8, 128)`. Apply dropout,
   `out_proj`, and dropout again.
6. Pass `out` through `lm_head` to get logits `(2, 8, 50257)` and compute
   cross entropy against the targets.

    x = token_embedding[idx] + position_embedding(arange(T))
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    scores = (q @ k.transpose(-2, -1)) / sqrt(128)
    scores = where(tril[:T, :T] == 0, -inf, scores)
    weights = softmax(scores, dim=-1)
    out = weights @ v
    logits = lm_head(out)

## What changed in the code

`smalllm/chapters/ch03_attention/model.py` defines the single-head model.
`Config` (lines 25-29) sets `vocab_size = 50257`, `context_size = 128`,
`n_embd = 128`, `dropout = 0.1`. `CausalSelfAttention` starts at line 32; q,
k, v projections are lines 37-39 and run at lines 52-54. Scores are line 57,
mask line 58, softmax line 60, value mix line 62, and `out_proj` line 63.
`LanguageModel` (line 66) adds token and position embeddings at line 91,
applies the attention mix at line 92, then `lm_head` at line 94. Parameter
count is 12,998,097.

## Result

| Field | Value |
|---|---|
| Params | not measured yet |
| Val BPB | not measured yet |
| Uniform BPB | not measured yet |
| Wall time | not measured yet |
| Device | not measured yet |

No measured row exists yet, so there is no BPB to compare with chapter 04's
0.8665. Shapes and 12,998,097 parameters are verified from the code; quality
is not. A run on the same split and token budget would show what the
attention mix buys over chapter 02's fixed window.

## Run it

```sh
python -m smalllm.core.train --chapter ch03_attention --seed 1 --device cuda
```

## What to notice

The causal mask makes training match generation: row i reads j <= i, never
j > i. Without it, the model could peek at the next token during training and
its loss would fall for a reason absent at generation.

One head means one 128-wide query, key, and value space. Chapter 04 reshapes
the same projections into 8 heads of 16 dimensions each, so each head can
score a different relation; the projection width stays 128.

This model has no residual connection and no normalization. Its output is one
attention mix followed directly by a linear head. Chapter 04 adds two
residual sublayers per block, LayerNorm, and 8 stacked blocks; attention
alone is not the whole architecture.

## Paper

Bahdanau, Cho and Bengio (2015), "Neural Machine Translation by Jointly
Learning to Align and Translate", https://arxiv.org/abs/1409.0473. The paper
adds attention to an encoder-decoder: the decoder forms a query from its
state, scores every encoder position, and takes a weighted sum of their
representations, so alignment is learned from content instead of a
fixed-length vector.

Vaswani et al. (2017), "Attention Is All You Need",
https://arxiv.org/abs/1706.03762. The paper replaces recurrence with scaled
dot-product attention: `Q K^T / sqrt(d_k)` followed by a softmax and a
weighted sum of `V`, which is the operation in this chapter's
`CausalSelfAttention`.

**Paper figure:** [open the figure](../diagrams/ch03_attention_paper.html)

The figure redraws the left panel of Figure 2 of Vaswani et al. (2017) with
the shape example `B = 2`, `T = 8`, `C = 128` and the chapter's causal mask
added: scores are `(2, 8, 8)`, scaled by `1 / sqrt(128)`, masked to `-inf`
where `j > i`, softmaxed per row, and mixed with `v`. For `T = 8` the lower
triangle keeps 36 of 64 cells; the model has 12,998,097 parameters and no
measured BPB row yet.
