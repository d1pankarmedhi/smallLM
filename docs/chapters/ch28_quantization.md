# Chapter 28: Weight-only quantization

**Diagram:** [open the figure](../diagrams/ch28_quantization.html)

## First principles

A float32 parameter takes 4 bytes. The default model has 14,564,945
parameters, so its weights occupy 14,564,945 x 4 = 58,259,780 bytes. Outside
the blocks sit the token embedding (6,432,896 values), position embedding
(65,536) and output head (6,432,896 weights plus a 50,257 bias). The 8 blocks
hold 1,583,104 parameters, 1,572,864 of them weights in 48 linear layers.

Each linear layer stores a matrix `(out_features, in_features)`; each row is
one dot product. Eight bits cuts a weight to one quarter, 4 bits
to one eighth. Rounding every weight fails because rows differ in scale: a
row with absmax 0.01 would round to zero sharing a scale with a row of absmax
2.0. Symmetric per-row quantization uses
`scale = absmax(row) / qmax`, with `qmax` 127 for 8 bits and 7 for 4 bits,
stores `q = clamp(round(w / scale), -qmax, qmax)`, and rebuilds
`w_hat = q x scale`. Loss is rounding error of at most half a step; the 4-bit
step is 127 / 7 = 18.1 times coarser.

## The idea

Keep the finished float32 model and swap the linear layers inside the blocks
for `QuantizedLinear`. Each stores int8 values and one float32 absmax scale
per output row, dequantizing inside `forward`. Nothing is retrained and
there is no calibration: this is post-training quantization. Embeddings,
LayerNorm, output head and biases stay float32, so the byte count shows how
much storage lives in quantizable layers.

## Step by step

1. Build the default model, optionally loading a float32 checkpoint.
2. `quantize_model` walks `model.blocks`; `_replace_linears` swaps each
   `nn.Linear` for `QuantizedLinear(linear, bits)`. Layers outside the blocks
   are untouched.
3. In the constructor set `qmax = (1 << (bits - 1)) - 1`,
   `row_absmax = weight.abs().amax(dim=1).clamp(min=1e-8)` and
   `scale = row_absmax / qmax`, then store
   `qweight = round(weight / scale[:, None]).clamp(-qmax, qmax)` as int8;
   bias stays float32.
4. In `forward`, rebuild
   `weight = qweight.to(x.dtype) * scale.to(x.dtype)[:, None]` and call
   `F.linear(x, weight, bias)`.
5. `run.py` evaluates fp32, int8 and int4 from deep copies with
   `weight_bytes` and val BPB.

```
qmax = 127 for 8 bits, 7 for 4 bits
scale[row] = max(abs(weight[row])) / qmax
qweight = round(weight / scale) clamped to [-qmax, qmax]
weight_hat = qweight * scale        # inside forward
```

For the row `[0.5, -1.0, 0.2, 0.0]`, 8 bits stores `[64, -127, 25, 0]` and
rebuilds `[0.5039, -1.0, 0.1969, 0.0]`; 4 bits stores `[3, -7, 1, 0]` and
rebuilds `[0.4286, -1.0, 0.1429, 0.0]`.

## What changed in the code

In `smalllm/chapters/ch28_quantization/model.py`, `QuantizedLinear` (lines
35-72) quantizes in its constructor and dequantizes in `forward` (lines
69-72). `_replace_linears` (lines 75-80) is the recursive swap, and
`quantize_model` (lines 83-95) applies it only to `model.blocks`. The config
(lines 26-32) is chapter 04's: vocab_size 50257, context_size 512, n_embd 128,
n_head 8, n_layer 8, giving 48 quantized linears. `run.py`'s `weight_bytes`
charges `bits` per quantized weight, 32 bits per row scale, and 4 bytes per
remaining float32 parameter.

## Result

not measured yet. There is no `results/ch28_quantization.json` and no
trained-checkpoint BPB numbers to quote. On a trained checkpoint, `run.py`
evaluates the same weights at fp32, int8 and int4, reports weight bytes and
val BPB, and writes `results/ch28_quantization_seed1337.json`. The weights
are chapter 04's default model: Params 14564945 and Val BPB 0.8665 in
`results/ch04_transformer.json`.

Storage follows from the default config and `weight_bytes`: fp32 is
58,259,780 bytes, int8 53,578,052 bytes, int4 52,791,620 bytes, saving 8.0%
and 9.4%. Only the 1,572,864 block-linear weights are quantized; embeddings
and head hold 12,931,328 float32 values.

## Run it

```sh
python -m smalllm.chapters.ch28_quantization.run --corpus data/tinystories_valid.txt --checkpoint path.pt
```

Without `--checkpoint` it keeps random initialization and says so; its BPB
sits near the uniform baseline, testing the quantization code, not the
quality cost.

## What to notice

The saving is small because embeddings and the output head stay float32; the
head alone is larger than all 48 block linears, so only 10.8% of parameters
are quantized.

The int4 variant does not pack two values per byte. `qweight` is an int8
tensor with values in `[-7, 7]`, so resident memory stays one byte per weight;
`weight_bytes` charges 0.5 bytes per int4 weight, the size after packing,
which this chapter does not implement.

Dequantization happens in `forward`, so this saves storage but not necessarily
time. Watch bytes saved per BPB lost against 0.8665; until
`run.py` runs on a trained checkpoint, there is no measured BPB.

## Paper

Dettmers, Lewis, Belkada and Zettlemoyer (2022), "LLM.int8(): 8-bit Matrix
Multiplication for Transformers at Scale", https://arxiv.org/abs/2208.07339,
uses absmax quantization to scale values into the int8 range [-127, 127], with
vector-wise scaling constants and a mixed-precision decomposition that isolates
outlier feature dimensions. It reports loading 175B-parameter checkpoints in
int8 without performance degradation. Frantar et al. (2023), "GPTQ: Accurate
Post-Training Quantization for Generative Pre-trained Transformers",
https://arxiv.org/abs/2210.17323, adds one-shot post-training weight
quantization based on approximate second-order information, reporting 3 or 4
bits per weight on 175B-parameter models in about four GPU hours with
negligible accuracy degradation. Lin et al. (2024), "AWQ: Activation-aware
Weight Quantization for LLM Compression and Acceleration",
https://arxiv.org/abs/2306.00978, protects a small set of salient weight
channels selected from activation statistics and reports better 4-bit
quantization than prior work.

This chapter is the simplest case: symmetric per-output-row absmax
quantization with round-to-nearest, no calibration and no error compensation,
applied only to the 48 linear layers inside the blocks. No BPB is measured yet;
`results/ch28_quantization.json` does not exist. Storage comes from the
chapter's byte accounting: 58,259,780 bytes in fp32, 53,578,052 bytes in int8
(8.0% less) and 52,791,620 bytes in int4 (9.4% less), because 12,931,328
embedding and head values stay fp32.

**Paper figure:** [open the figure](../diagrams/ch28_quantization_paper.html)

Drawn from the absmax quantization method in Dettmers et al. (2022), the
figure follows one output row through `QuantizedLinear`: row absmax, scale
`absmax / qmax` with qmax 127 for 8 bits or 7 for 4 bits, rounding and clamping
to int8 codes, then dequantization `q * scale` inside `forward`. It shows the
chapter's worked row [0.5, -1.0, 0.2, 0.0] at both bit widths and notes that
int4 values stay in [-7, 7] inside an int8 tensor.

