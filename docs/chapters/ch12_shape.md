# Chapter 12: Width versus depth

**Diagram:** [open the figure](../diagrams/ch12_shape.html)

## First principles

A transformer's shape is set by two numbers: width `n_embd`, how many numbers
represent each token in the residual stream, and depth `n_layer`, how many
blocks process them. Chapter 04 uses width 128 and 8 layers, 14,564,945
parameters. Parameters come from the token embedding (50,257 * 128), the
learned position table (512 * 128), the output head, and the blocks. Each
block adds attention and an MLP, and a residual connection lets information
pass through many layers. A wider model has larger matrices per block; a
deeper model has more blocks. A parameter is one learned weight, and loss is
cross-entropy on next-token prediction.

Both shapes spend the same budget, and the question is how to divide it.
Width buys larger matrix multiplies and more features per layer. Depth buys
more sequential steps, each a full attention-plus-MLP transformation. At a
fixed budget the two are not equivalent: doubling layers adds sequential
nonlinear steps, while widening makes each step more expressive.

## The idea

Keep the code identical to chapter 04 and change only the shape: width 96 and
43 layers, 14,545,681 parameters, close to the baseline's 14,564,945 (a
difference of 19,264). Work on small language models (MobileLLM, Liu et al.
2024) reported that depth helps at this scale. Depth also has a cost: each
layer depends on the one before it, and many small blocks lower throughput.

## Step by step

The block structure is unchanged. With `n_embd = 96` and `n_head = 8`,
`head_dim = 96 / 8 = 12`. The MLP hidden width is `4 * 96 = 384`. Weights in
one block:

```
q, k, v projections: 3 * 96 * 96                     = 27,648
output projection:   96 * 96 + 96                    =  9,312
MLP:                 96 * 384 + 384 + 384 * 96 + 96  = 74,208
two LayerNorms:      2 * 2 * 96                      =    384
total per block                                      = 111,552
```

Forty-three blocks give 4,796,736 weights, against 1,583,104 for chapter 04's
8 blocks. The smaller width reduces the embedding, position and output-head
weights enough to pay for the extra layers and land near the old parameter
count.

## What changed in the code

Only the config changes in `smalllm/chapters/ch12_shape/model.py`: `n_embd =
96` at line 23, `n_head = 8` at line 24, `n_layer = 43` at line 25. Everything
else matches chapter 04: learned absolute position table, multi-head
attention with the tril mask (lines 29-59), 4x ReLU MLP (lines 62-72),
pre-norm residual block (lines 76-87), final LayerNorm, untied output head
with bias.

## Result

| Field | Value |
|---|---|
| Params | 14545681 |
| Val BPB | 0.8112 |
| Uniform BPB | 3.837 |
| Wall time (s) | 2035.8 |
| Train tokens/s | 9822.4 |
| Device | Tesla T4 |

0.8112 is 0.0553 below chapter 04's 0.8665 at a matching parameter count, so
the deep thin shape wins on quality. The gap is well outside seed noise
(chapter 04's three-seed standard deviation is 0.0008). The cost is speed:
2035.8 s against 556.0 s, and 9822.4 tokens/s against 35962.8, about 3.7
times slower. Because batch 16 did not fit, 20M tokens took 4,882 steps
instead of 2,441. The result changing under a sweep of widths and depths, or
a longer budget erasing the gap, would change the reader's view. No sweep is
run here, so 96 by 43 is one point.

## Run it

```sh
python -m smalllm.core.train --chapter ch12_shape --seed 1 --device cuda --set batch_size=8
```

`--set batch_size=8` is required: at batch 16 the 43-layer model ran out of
memory on a T4. Half the batch size means twice the steps for the same 20M
token budget (4882 steps), which is why the wall time is larger.

## What to notice

Width and depth are not interchangeable at equal parameters. The wide model
makes one expensive pass per layer with larger matmuls; the deep model makes
43 cheaper passes in sequence. The measured BPB says the sequential version
fits this data better at this budget.

Depth has an operational price. The 43-layer model did not fit at batch 16 on
a T4 and needed batch 8. At 4,882 steps and 2035.8 s it is about 3.7 times
slower per token than the baseline, so better BPB is only one side of the
trade.

This chapter changes no code: chapter 04's model is a shape choice, and the
table isolates its effect. Two config values, `n_embd` and `n_layer`, move
while the logic and training pipeline stay fixed. The result is one seed on
one corpus (TinyStories); "depth always beats width" would need a sweep of
shapes and scales.

## Paper

- Liu et al. (2024), "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases", https://arxiv.org/abs/2402.14905. Studies sub-billion-parameter language models and reports that deep and thin architectures, with embedding sharing and grouped-query attention, give a 2.7%/4.3% accuracy gain over prior 125M/350M models. Its Figure 4 reports that deeper and thinner models generally outperform wider and shallower counterparts at comparable sizes.
- Kaplan et al. (2020), "Scaling Laws for Neural Language Models", https://arxiv.org/abs/2001.08361. Finds power-law scaling of loss with parameters, data and compute, and reports that other architectural details such as width or depth have minimal effects within a wide range, which sets the large-scale prior against the depth result measured here.

The figure below is drawn from the deep-and-thin comparison in MobileLLM Figure 4 and from this chapter's two measured shapes, not from a redrawn paper panel. The layer stacks show 8 blocks of width 128 at 197,888 weights per block against 43 blocks of width 96 at 111,552 weights per block, for 14,564,945 and 14,545,681 parameters. The measured result is 0.8112 BPB at 9,822 tokens/s and 2036 s for the deep-thin shape against 0.8665 BPB at 35,963 tokens/s and 556 s for the wide baseline; it is one seed at one budget, not a width-depth sweep.

**Paper figure:** [open the figure](../diagrams/ch12_shape_paper.html)
