# Chapter 04: The transformer baseline

**Diagram:** [open the figure](../diagrams/ch04_transformer.html)

## First principles

The transformer baseline adds what chapter 03 left out: residuals,
normalization, and a feed-forward block. A token id maps to a 128-number
embedding plus a position embedding for its place in the 512-token context.
The sum enters 8 identical blocks. Each block has two sublayers, each reading
a LayerNorm copy of the stream before a residual add:

    x = x + attn(ln1(x))
    x = x + mlp(ln2(x))

Attention splits its 128-wide projections into 8 heads of 16 dimensions
(`head_dim = 128 // 8`), runs causal scaled dot-product attention in each,
and concatenates the results. The MLP is 128 -> 512 -> ReLU -> 128. A final
LayerNorm feeds an output head `(128, 50257)` with a bias. Softmax over the
50,257 logits gives the next-token distribution.

Residual connections and LayerNorm make deep stacks trainable; pre-LayerNorm
keeps each sublayer input at a predictable scale. This is the decoder-only
transformer of Vaswani et al. (2017) as used by GPT-2 (Radford et al. 2019):
`vocab_size = 50257`, `context_size = 512`, `n_embd = 128`, `n_head = 8`,
`n_layer = 8`, `dropout = 0.1`. The model has 14,564,945 parameters.

## The idea

Build the full small GPT-2 stack: embeddings, 8 pre-norm residual blocks
(multi-head causal attention plus a 4x ReLU MLP), a final LayerNorm, and an
untied output head with a bias. Later chapters change one piece of this file
and are scored against its 0.8665 BPB; chapter 05 first removes the untied
head and bias.

## Step by step

Batches are `batch_size = 16` windows of `context_size = 512`: 8,192 tokens
per step, so 20,000,000 tokens is 2,441 steps.

1. Embed ids `(16, 512)` with `token_embedding` and add `position_embedding`
   for positions 0 to 511, giving `x` of shape `(16, 512, 128)`.
2. In each of the 8 blocks, `ln1(x)` feeds attention. q, k, v reshape to
   `(16, 8, 512, 16)`; scores `(16, 8, 512, 512)` are scaled by
   `1 / sqrt(16)`, masked with `tril`, softmaxed, and mixed with v. The
   result reshapes to `(16, 512, 128)`, passes `out_proj`, and is added to
   `x`.
3. `ln2(x)` feeds the MLP: 128 -> 512 -> ReLU -> 128, then dropout and a
   second residual add.
4. After 8 blocks, `ln_f` normalizes the stream and `lm_head` projects to
   logits `(16, 512, 50257)`. Cross entropy against shifted targets gives the
   loss; AdamW updates all parameters.

    x = token_embedding[idx] + position_embedding(arange(T))
    for block in blocks:                # 8 blocks
        x = x + attn(ln1(x))            # 8 heads, causal
        x = x + mlp(ln2(x))             # 128 -> 512 -> 128
    logits = lm_head(ln_f(x))           # (B, T, 50257)

## What changed in the code

`smalllm/chapters/ch04_transformer/model.py` is the baseline. `Config` (lines
22-28) sets `vocab_size = 50257`, `context_size = 512`, `n_embd = 128`,
`n_head = 8`, `n_layer = 8`, `dropout = 0.1`. Multi-head attention is lines
31-61 (head split 51-53, scores and mask 55-57, output projection 61); the
MLP is lines 64-75 (4x width, line 68); the pre-norm block is lines 78-89.
`LanguageModel` (line 92) has embeddings 96-97, blocks 98, final LayerNorm
99, and `lm_head` with bias 100. Token embedding holds
6,432,896 parameters; each block 197,888; head 6,483,153.

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (mean over 3 seeds) | 0.8665 |
| Val BPB std | 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Train tokens/s | 35962.8 |
| Device | Tesla T4 |

0.8665 BPB is the mean over seeds 1, 2, and 3, with std 0.0008. It is 1.2134
below the chapter 00 unigram floor of 2.0799 and 0.4580 below chapter 01's
bigram score. Treat later single-seed differences under 0.002 as near this
noise, and compare only runs with the same split, tokenizer, and budget;
another corpus or context length defines another baseline.

## Run it

```sh
python -m smalllm.core.train --chapter ch04_transformer --seed 1 --device cuda
```

The row above averages seeds 1, 2 and 3, recorded with
`python scripts/run_chapters.py --chapters ch04_transformer --seeds 1,2,3`.

## What to notice

Residual connections and pre-LayerNorm make 8 blocks trainable. Each sublayer
writes a correction back to the stream, keeping a direct path through the
stack.

The 8 heads share one 128-wide q, k, v projection. The reshape
`(B, T, 8, 16)` adds no parameters; each head scores on its own 16-dimensional
subspace, scaled by `1 / sqrt(16)`, not `1 / sqrt(128)`.

Token embedding plus output head is 6,432,896 + 6,483,153 = 12,916,049 of
14,564,945; the 8 blocks hold 1,583,104. This imbalance is why chapter 05's
weight tying moves the count so far.

## Paper

Vaswani et al. (2017), "Attention Is All You Need",
https://arxiv.org/abs/1706.03762. The paper introduces the transformer block
used here: multi-head scaled dot-product attention, a per-position
feed-forward network, residual connections, and layer normalization.

Radford et al. (2019), "Language Models are Unsupervised Multitask Learners",
https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf.
GPT-2 is a decoder-only transformer with the 50,257-token vocabulary and
layer normalization moved to the input of each sub-block (pre-LN); this
chapter follows that stack. He, Zhang, Ren and Sun (2016), "Deep Residual
Learning for Image Recognition", https://arxiv.org/abs/1512.03385, showed that
residual connections make deeper networks easier to optimize. Xiong et al.
(2020), "On Layer Normalization in the Transformer Architecture",
https://arxiv.org/abs/2002.04745, showed that placing layer normalization
inside the residual block keeps gradients well behaved at initialization.

**Paper figure:** [open the figure](../diagrams/ch04_transformer_paper.html)

The figure redraws the decoder side of Figure 1 of Vaswani et al. (2017) as
one pre-LN block from the chapter code: `x + attn(ln1(x))` with 8 heads of
16 dimensions, then `x + mlp(ln2(x))` with the 4x ReLU MLP, followed by
`ln_f` and the 50,257-wide head. The full model runs 8 such blocks for
14,564,945 parameters and 0.8665 BPB (mean of 3 seeds).
