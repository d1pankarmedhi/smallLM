# Chapter 28: Weight-only quantization

**Diagram:** [open the figure](../diagrams/ch28_quantization.html)

**Question:** A trained model is mostly weights. How much memory can you save
by storing them at 8 or 4 bits instead of 32, and what does that cost in
prediction quality?

**What changed:** `smalllm/chapters/ch28_quantization/model.py` adds
`QuantizedLinear` (lines 35-72), which stores a linear layer's weight as int8
(or int4-range values kept in an int8 tensor) with one float32 absmax scale
per output row, and dequantizes the weight inside `forward`. `quantize_model`
(lines 83-95) swaps every `nn.Linear` inside the transformer blocks for
`QuantizedLinear`. The token and position embeddings and the output head stay
in float32, so the table shows exactly how many bytes live in the layers that
can be quantized. There is no training and no calibration.

**Why it works:** Symmetric per-row quantization divides each output row by
its own largest magnitude divided by qmax (127 for 8 bits, 7 for 4 bits) and
rounds to the nearest integer, so the scale adapts to each row's range. The
cost is rounding error, small at 8 bits and much larger at 4 bits. Nothing
here is trained: a checkpoint trained in float32 is quantized after the fact,
which is why it is called post-training quantization.

**Result:** not measured yet. There is no `results/ch28_quantization.json` in
the repository and no trained-checkpoint BPB numbers to quote, so no values
are shown here. The row is measured by running `run.py` on a trained
checkpoint: it evaluates the same weights at fp32, int8 and int4 and reports
the weight bytes and val BPB of each variant, then writes
`results/ch28_quantization_seed1337.json`. The weights measured are the
chapter 04 default model, whose row in `results/ch04_transformer.json` is
Params 14564945 and Val BPB 0.8665.

**Run it:**

```sh
python -m smalllm.chapters.ch28_quantization.run --corpus data/tinystories_valid.txt --checkpoint path.pt
```

Without `--checkpoint` the script keeps the random initialization and says so;
its BPB then sits near the uniform baseline, which measures the quantization
code but not the quality cost on a trained model.

**What to notice:** The comparison to watch is bytes saved per BPB lost,
against the 0.8665 fp32 score of the same checkpoint. Until the script has
been run on a trained checkpoint, this chapter has no measured BPB to report.
