# Chapter 19: Batch size and gradient accumulation

**Diagram:** [open the figure](../diagrams/ch19_batch.html)

## First principles

A batch is the set of rows in one forward pass. With `batch_size = 16` and
`context_size = 512`, one forward sees 16 * 512 = 8192 tokens. Each position
predicts the next token; the average cross entropy is the loss. Backward
computes a gradient, one partial derivative per parameter for all 14564945
parameters, and an optimizer step uses those gradients to update weights,
with the learning rate setting the step size. At 20000000 tokens and 8192
tokens per step, the baseline takes 2441 steps.

Memory is set by the micro-batch, the rows in one forward and backward pass.
Gradient accumulation gets a larger batch without a larger forward: run
several micro-batches of 16, accumulate their gradients, and take one
optimizer step. Four micro-batches give an effective batch of 64 rows.

## The idea

Keep chapter 04's model and token budget; change one config default,
`grad_accum = 4`. The harness divides each micro-batch loss by 4 before
backward, so accumulated gradients are the mean over four micro-batches, and
steps the optimizer once per group of four. Gradients are linear in the batch,
so this equals one batch of 64 up to rounding. Because the budget is fixed in
tokens, a 4x larger effective batch gives 4x fewer optimizer steps: 610
instead of 2441. With `lr = 0.001` unchanged, the run gets a quarter of the
updates.

## Step by step

1. `tokens_per_step = 16 * 512 * 4 = 32768`; `steps = 20000000 // 32768 =
   610`; tokens seen are 610 * 32768 = 19988480.
2. Each step runs four micro-batches of shape (16, 512) and backpropagates
   `loss / 4`, accumulating gradients.
3. After the fourth, the harness unscales, clips the gradient norm at 1.0,
   steps optimizer and scheduler, and zeroes gradients.
4. The cosine schedule is built from 610 steps, with 100 warmup steps and
   floor 0.0001. Validation BPB is 1.3255 at step 200, 1.1313 at 400, 1.0612
   at 600, and 1.0596 at 610; the baseline at step 610 would have 1831 steps
   left.

```text
steps = 20000000 // (16 * 512 * 4)      # 610
for step in range(steps):
    for i in range(4):
        x, y = batcher.next(device)     # (16, 512)
        _, loss = model(x, y)
        scaler.scale(loss / 4).backward()
    clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
```

## What changed in the code

Model code is chapter 04 unchanged (14,564,945 parameters). The one model-side
change is `smalllm/chapters/ch19_batch/model.py` line 31: `grad_accum: int =
4` in Config. The loop lives in `smalllm/core/train.py`: line 99 computes
`tokens_per_step = batch_size * context_size * grad_accum`, line 100 computes
`steps = budget_tokens // tokens_per_step`, lines 120-121 loop over steps and
micro-batches, line 125 divides the loss by `grad_accum` before backward, and
the optimizer steps once per outer iteration. Inherited defaults: batch 16,
context 512, budget 20000000, lr 0.001, 100 warmup steps, cosine decay to
0.0001, clip 1.0.

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 1.0596 |
| Uniform BPB | 3.837 |
| Wall time (s) | 544.1 |
| Train tokens/s | 36737.4 |
| Device | Tesla T4 |

1.0596 is 0.1931 worse than chapter 04's 0.8665, far outside the 0.0008 seed
noise. Wall time 544.1 s against 556.0 s and 36737.4 against 35962.8 tokens/s
show the same tokens moved at the same speed. What changed is 610 updates
instead of 2441 at the same learning rate, so the run is under-trained rather
than damaged. What would change the reader's mind: batch 64 with a larger
learning rate and matching warmup, or a longer budget, closing the gap; if it
still trails at a converged loss, the batch size itself is the problem.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch19_batch
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch19_batch --seed 1 --device cuda`.

## What to notice

Accumulation does not lower memory: each micro-batch is still 16 rows, and
peak memory was 7043.1 MB against the baseline 6987.6 MB. If 16 rows do not
fit, `grad_accum` will not help.

The division by `grad_accum` is what makes four micro-batches equal one batch
of 64. Without it the accumulated gradient is 4x larger, equivalent to a 4x
learning rate. Batch size and learning rate are also coupled: a 4x larger
batch normally needs a larger learning rate or more steps. This chapter holds
lr at 0.001 to measure that mismatch, and the gap is more than 200 times the
seed noise.

## Paper

- Goyal et al. (2017), "Accurate, Large Minibatch SGD: Training ImageNet in 1
  Hour", https://arxiv.org/abs/1706.02677. Shows that large minibatches need
  learning-rate changes to train well: a linear scaling rule that multiplies the
  learning rate by the batch-size ratio, plus a gradual warmup. With these it
  trains ResNet-50 at batch 8192 on 256 GPUs in about one hour and matches
  small-batch accuracy. This chapter deliberately holds `lr = 1e-3` instead, so
  the 4x batch gets a quarter of the updates (610 against 2,441).
- Smith et al. (2018), "Don't Decay the Learning Rate, Increase the Batch Size",
  https://arxiv.org/abs/1711.00489. Shows that increasing the batch size during
  training can follow the same training and test curves as decaying the learning
  rate, with fewer parameter updates, and that the batch size can be scaled in
  proportion to the learning rate.

**Paper figure:** [open the figure](../diagrams/ch19_batch_paper.html)

The top row shows one outer step from `train.py`: four micro-batches of shape
(16, 512) each have their loss divided by `grad_accum = 4`, their gradients are
summed, and one optimizer step is taken on the mean, for an effective batch of
64 rows. The bars below show why the fixed 20M-token budget gives 610 optimizer
steps instead of 2,441: `tokens_per_step = 16 * 512 * 4 = 32,768` and
`20,000,000 // 32,768 = 610`, so with the learning rate held at 1e-3 the run
reaches 1.0596 BPB.
