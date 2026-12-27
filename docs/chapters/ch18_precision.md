# Chapter 18: Precision and speed under the hood

**Diagram:** [open the figure](../diagrams/ch18_precision.html)

## First principles

One training step starts with a batch: 16 rows of 512 token ids, shape
(16, 512). A token is one vocabulary index (`vocab_size` 50257); the embedding
turns each id into a vector of length 128, giving (16, 512, 128). In each of 8
blocks, attention splits the 128 channels into 8 heads of 16 and compares each
position's query with the keys of earlier positions, producing scores of shape
(16, 8, 512, 512). The output head maps the final hidden state to 50257 logits
per position; softmax turns logits into probabilities, cross entropy gives the
loss, and backward computes one gradient per parameter.

The obvious approach is chapter 04's code: three separate q, k and v
projections, activations saved for backward, standard AdamW. It works but moves
more memory than the arithmetic needs: one float32 score tensor of shape
(16, 8, 512, 512) is 134 MB, and eight blocks of saved attention weights exceed
1 GB.

## The idea

Keep chapter 04's arithmetic and change only execution. One `c_attn` matrix of
shape (128, 384) replaces the three (128, 128) projections: the same 49152
weights, one matmul split into q, k and v. With `checkpoint_blocks` on, each
block goes through `torch.utils.checkpoint.checkpoint` and is recomputed in
backward. `fused_adamw` switches to a fused optimizer kernel, the harness
runs float16 autocast on CUDA, and `torch.compile` is opt-in via `compile`.

## Step by step

1. Batch (16, 512) goes through token and position embeddings to x of shape
   (16, 512, 128).
2. `c_attn` maps 128 -> 384; splitting the last dimension into three 128-wide
   pieces gives q, k and v, each reshaped to (16, 8, 512, 16).
3. Scores `q @ k^T` have shape (16, 8, 512, 512), scaled by
   `1 / sqrt(16) = 0.25`, masked to -inf for future positions, softmaxed,
   multiplied by v, and merged back to (16, 512, 128).
4. With `checkpoint_blocks` and gradients on, the block runs once in forward
   and again in backward to rebuild activations; off, it runs once.
5. `fused_adamw` makes `build_optimizer` request `torch.optim.AdamW(...,
   fused=True)` on CUDA, updating each parameter and both moments in one
   kernel. Autocast runs eligible ops in float16 while parameters and optimizer
   state stay float32; `GradScaler` scales the loss so small float16 gradients
   do not underflow.

```text
x = token_embedding(idx) + position_embedding(arange(T))
for block in blocks:
    if checkpoint_blocks and grad_enabled:
        x = checkpoint(block, x)   # recompute in backward
    else:
        x = block(x)               # c_attn: 128 -> 384, split q, k, v
logits = lm_head(ln_f(x))
```

## What changed in the code

In `smalllm/chapters/ch18_precision/model.py`, Config lines 50-51 set
`fused_adamw = True` and `checkpoint_blocks = False`. `c_attn` (line 61) has
weight shape (384, 128), and line 73 splits its output with `.split(C,
dim=-1)`. The checkpoint branch is lines 142-146, guarded by
`checkpoint_blocks` and `torch.is_grad_enabled()`.

Outside the model, `smalllm/core/optim.py` line 121 enables fused AdamW only
when `fused_adamw` and CUDA are both available. `smalllm/core/train.py` lines
107-109 set `use_amp` on CUDA, choose float16 autocast, and build `GradScaler`;
line 123 wraps the forward in `torch.autocast`. The inherited `compile = False`
turns on `torch.compile` only with `--set compile=True`.

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8659 |
| Uniform BPB | 3.837 |
| Wall time (s) | 544.5 |
| Train tokens/s | 36726.5 |
| Device | Tesla T4 |

0.8659 matches chapter 04's 0.8665 +- 0.0008: a 0.0006 gap, inside seed
noise, as expected when the arithmetic is unchanged. The win is execution:
544.5 s against 556.0 s, 36726.5 tokens/s against 35962.8. Peak memory was
6956.6 MB against 6987.6 MB, since checkpointing was off. With one seed, part
of a 2% wall-time gap could be noise; lower memory with `checkpoint_blocks=True`
at the same BPB would be stronger evidence.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch18_precision
```

The recorded row is seed 1 with checkpointing off, from
`smalllm.core.train --chapter ch18_precision --seed 1 --device cuda`.

## What to notice

Fused qkv is an exact rewrite: parameter count stays 14564945 and attention
math is unchanged. `fused_adamw=True` is silent on CPU because `build_optimizer`
falls back without CUDA. Checkpointing, when on, runs each block forward twice
during training (the code comment says 20-30% more compute) to lower activation
memory; evaluation has gradients off, so line 142 never triggers there.

Autocast is on for every CUDA chapter, so the difference from chapter 04 is
the fused qkv plus `fused_adamw`. `torch.compile` stays opt-in because the
docstring says it runs with `--set compile=True` on Linux/CUDA and may need
Triton on Windows. Larger models use the same mixed precision and checkpointing.

## Paper

No single paper covers all of chapter 18; the chapter combines three
implementation techniques and measures their effect on the same 14.6M model.

- Micikevicius et al. (2018), "Mixed Precision Training",
  https://arxiv.org/abs/1710.03740. Stores weights, activations, and gradients in
  IEEE half precision, keeps a single-precision master copy of the weights that
  accumulates updates, and scales the loss to avoid underflow in half-precision
  gradients. Figure 1 shows the mixed-precision training iteration for a layer;
  the paper reports roughly halved training memory and no loss in accuracy on
  models exceeding 100 million parameters.
- Chen, Xu, Zhang and Guestrin (2016), "Training Deep Nets with Sublinear Memory
  Cost", https://arxiv.org/abs/1604.06174. Recomputes forward activations during
  backward so an n-layer network trains in O(sqrt(n)) memory at the cost of one
  extra forward pass per minibatch; reports reducing a 1,000-layer ResNet from
  48 GB to 7 GB with about 30 percent additional running time.
- Ansel et al. (2024), "PyTorch 2: Faster Machine Learning Through Dynamic
  Python Bytecode Transformation and Graph Compilation", ASPLOS 2024,
  https://doi.org/10.1145/3620665.3640366. Describes `torch.compile`, the
  graph-compilation path this chapter leaves opt-in behind `--set compile=True`.

**Paper figure:** [open the figure](../diagrams/ch18_precision_paper.html)

The forward row maps to `CausalSelfAttention`: one `c_attn` weight of shape
(384, 128) turns the hidden state into 384 channels that `.split(C, dim=-1)`
divides into q, k, and v under float16 autocast (on CUDA). The backward row
shows a checkpointed block being recomputed (dashed arrow), the scaled loss
being unscaled and clipped, and fused AdamW updating float32 master weights;
the measured row is 0.8659 BPB against chapter 04's 0.8665 +- 0.0008, at 544.5 s
and 36,726.5 tokens/s.
