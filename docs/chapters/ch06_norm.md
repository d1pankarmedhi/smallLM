# Chapter 06: RMSNorm

**Diagram:** [open the figure](../diagrams/ch06_norm.html)

## First principles

Normalization keeps the scale of activations predictable from layer to layer.
LayerNorm takes a vector `x` of length 128, subtracts its mean, divides by
the square root of its variance plus `eps`, then multiplies by a learned
weight and adds a learned bias, both of length 128. That is 256 learned
parameters per norm. RMSNorm keeps only the rescaling. It divides by the root
mean square, `sqrt(mean(x^2) + eps)`, multiplies by a learned weight of
length 128, and drops the mean subtraction and the bias. In formula form:

    LayerNorm: y = (x - mean(x)) / sqrt(var(x) + eps) * w + b
    RMSNorm:   y = x / sqrt(mean(x^2) + eps) * w

The chapter 04 baseline has 17 LayerNorms: two in each of 8 blocks (before
attention and before the MLP) plus one final norm. Each RMSNorm removes one
128-wide bias, so 17 x 128 = 2,176 parameters disappear. Parameters fall from
14,564,945 to 14,562,769. The model is otherwise identical: 8 layers, 8
heads, width 128, context 512.

## The idea

Replace every `nn.LayerNorm` in the chapter 04 baseline with `RMSNorm`, from
Zhang and Sennrich (2019). LayerNorm centers and scales; RMSNorm only
rescales. The job of normalization is to keep the input to each sublayer at a
usable scale, and the paper reported that the simpler rescaling is just as
good. Removing the mean and bias saves arithmetic and parameters. RMSNorm is
the normalization used in Llama, Gemma, and Qwen.

## Step by step

1. At each of the 17 norm layers, the incoming tensor has shape `(B, T, 128)`.
   `RMSNorm` casts it to float32, computes the mean of squares over the last
   axis with `keepdim=True`, adds `eps = 1e-6`, and takes `rsqrt` (one over
   the square root). The scale has shape `(B, T, 1)`.
2. Multiply the float32 input by that scale and by the learned weight of
   shape `(128,)`. The result is cast back to the input dtype. Each 128-wide
   vector is rescaled by one number and then stretched per dimension by the
   learned weight.
3. In the block, `ln1` is applied before attention and `ln2` before the MLP,
   exactly as in chapter 04. The final `ln_f` is applied before `lm_head`.
4. Train with the same harness. The output is the same shape: logits
   `(B, T, 50257)`.

    x32 = x.float()
    scale = rsqrt(mean(x32^2, dim=-1, keepdim=True) + 1e-6)
    y = x32 * scale * weight       # weight shape (128,), initialized to ones

## What changed in the code

`smalllm/chapters/ch06_norm/model.py` defines `RMSNorm` at lines 30-45. The
constructor at lines 37-40 stores `eps = 1e-6` and a parameter `weight` of
ones; the forward pass at lines 42-45 does the float32 mean-square, `rsqrt`,
and rescale. The three replacements are at line 98 (`ln1`), line 100 (`ln2`),
and line 116 (`ln_f`). Because `RMSNorm` has no bias, `_init_weights` also
needs an explicit branch at lines 128-129 to keep the weight at ones. Config
(lines 21-27) is unchanged from chapter 04.

## Result

| Field | Value |
|---|---|
| Params | 14562769 |
| Val BPB | 0.8681 |
| Uniform BPB | 3.837 |
| Wall time (s) | 571.0 |
| Train tokens/s | 35021.5 |
| Device | Tesla T4 |

0.8681 BPB is 0.0016 above chapter 04's 0.8665. That is about twice the
baseline seed noise of +- 0.0008, from one seed (seed 1), so it does not show
that RMSNorm harms quality. The change does show a simpler layer: 2,176
fewer parameters and no mean or bias computation. A multi-seed run would tell
whether the small gap is real; on one seed, RMSNorm does not improve BPB, and
it does not clearly worsen it.

## Run it

```sh
python -m smalllm.core.train --chapter ch06_norm --seed 1 --device cuda
```

## What to notice

The saving is in parameters and operations, not measured wall time. This run
took 571.0 s at 35,021.5 tokens/s against chapter 04's 556.0 s at 35,962.8
tokens/s. The two runs used separate single seeds; this measurement does not
show a speed win.

The float32 cast is deliberate. Under mixed-precision training the input can
be float16; computing `mean(x^2)` in float16 can lose range or precision.
The code lifts x to float32 for the reduction, then returns the result in the
input dtype. `eps = 1e-6` keeps the square root safe when a vector is all
zeros.

Normalization keeps the residual stream at a predictable scale before each
sublayer. RMSNorm keeps that job and drops the centering step. That a model
without centering still trains and scores close to the LayerNorm baseline is
the point of the chapter.

## Paper

Ba, Kiros and Hinton (2016), "Layer Normalization",
https://arxiv.org/abs/1607.06450, proposed computing the mean and variance for
normalization from all summed inputs to a layer for a single training case,
rather than across a mini-batch. Each neuron also keeps its own adaptive gain
and bias, and the computation is identical at training and test time; the paper
reports substantially reduced training time on sequence tasks and stable
recurrent dynamics. Zhang and Sennrich (2019), "Root Mean Square Layer
Normalization", https://arxiv.org/abs/1910.07467, argue that LayerNorm's
re-centering is dispensable and propose RMSNorm, which keeps only the
root-mean-square rescaling and a learned gain. They report comparable
performance to LayerNorm while reducing running time by 7% to 64% across
different models.

**Paper figure:** [open the figure](../diagrams/ch06_norm_paper.html)

The figure contrasts the two norms on a (B, T, 128) vector: LayerNorm subtracts
the mean, divides by sqrt(var(x) + eps), then applies weight and bias, while
RMSNorm divides by sqrt(mean(x^2) + eps) and applies weight only. In the chapter
code `RMSNorm` (lines 30-45) replaces all 17 `nn.LayerNorm` modules, dropping 17
biases of width 128 for 2,176 fewer parameters; the model has 14,562,769
parameters and measures 0.8681 BPB.
