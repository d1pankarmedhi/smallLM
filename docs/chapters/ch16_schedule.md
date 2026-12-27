# Chapter 16: Initialization and learning-rate schedule

**Diagram:** [open the figure](../diagrams/ch16_schedule.html)

**Question:** With the architecture and the data fixed, how much of the final
score comes from initialization and from the shape of the learning-rate curve?

## First principles

Chapter 04's block computes `x = x + attn(ln1(x))` and then
`x = x + mlp(ln2(x))`. The vector `x`, shape `(B, T, 128)`, is the residual
stream: every sublayer reads it and writes its result back by addition. At
step 0 the model has 16 such writes (two per block, 8 blocks) with weights of
std 0.02. A LayerNorm output has unit variance, so a 128-input
linear layer with weight std 0.02 produces outputs of std
`0.02 * sqrt(128) = 0.226`; sixteen branches add variance `16 * 0.226^2 =
0.819`, std near 0.9. The stream starts noisy.

AdamW's step size depends on running estimates of the gradient mean and
variance. Those estimates start at zero, so a full learning rate right after
initialization takes large noisy steps. Warmup starts at 0.1 x lr and rises
linearly while estimates fill in; cosine decay then lowers lr from 1e-3 to
`min_lr`.

## The idea

Two training changes. Scale the two projections that write into the residual
stream, `attn.out_proj` and the second MLP linear, by `1 / sqrt(2 * n_layer)`
after initialization. With 8 layers that factor is `1 / sqrt(16) = 0.25`, so
their weights start at std 0.005 instead of 0.02 and each residual write starts
4x smaller. This is the scaled residual initialization of the GPT-2 paper. Set
the recipe defaults `warmup_steps = 150` and `min_lr = 1e-4`, and allow `--set
schedule=wsd` for warmup-stable-decay from MiniCPM (Hu et al. 2024).

## Step by step

1. Initialize every Linear and Embedding weight with std 0.02.
2. Multiply `block.attn.out_proj.weight` and `block.mlp.net[2].weight` by 0.25
   in every block (16 matrices, no parameter or shape change). All other
   weights stay at std 0.02.
3. Train with AdamW at lr 1e-3, betas (0.9, 0.95), eps 1e-9, weight decay 0.1
   and grad clip 1.0, for 2,441 steps.
4. Warmup covers `min(150, 2441 // 4) = 150` steps, linear from 1e-4 to 1e-3.
   Cosine decays over the remaining 2,291 steps to `min_lr = 1e-4`.
5. WSD uses the same warmup, holds 1e-3 from step 150 to 1,952, then decays
   to 1e-4 over the last 488 steps.

```
# scaled residual init, n_layer = 8
resid_scale = 1 / sqrt(2 * 8)                 # 0.25
for block in blocks:
    block.attn.out_proj.weight *= resid_scale # std 0.02 -> 0.005
    block.mlp.net[2].weight     *= resid_scale

# cosine (default)
step < 150:  lr linear 1e-4 -> 1e-3
step >= 150: lr cosine -> 1e-4 over 2,291 steps
```

## What changed in the code

`smalllm/chapters/ch16_schedule/model.py`: Config lines 45-46 set
`warmup_steps = 150` and `min_lr = 1e-4`; lines 125-129 apply `resid_scale =
1 / sqrt(2 * n_layer)` to `out_proj` and `mlp.net[2]` after `_init_weights`
runs. The scheduler is in `smalllm/core/train.py`, `build_scheduler` lines
49-58, and `wsd_lambda` in `smalllm/core/optim.py` lines 144-158. Parameter
count and shapes are identical to chapter 04 (14,564,945).

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8465 |
| Uniform BPB | 3.837 |
| Wall time (s) | 558.2 |
| Train tokens/s | 35822.2 |
| Device | Tesla T4 |

0.8465 is 0.0200 below the 0.8665 baseline with the same 14,564,945
parameters and about the same wall time (558.2 s against 556.0 s), so the gain
is the training recipe. The gap is 25 times the 0.0008 std,
though the row is one seed. The run combines residual scaling and warmup
100 -> 150, so it cannot separate their contributions. What should change the
reader's mind: two ablation runs, one per change, splitting the 0.0200. WSD
has no measured row; the table uses cosine.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch16_schedule
```

The recorded row is seed 1 with the default cosine schedule, from
`smalllm.core.train --chapter ch16_schedule --seed 1 --device cuda`.

## What to notice

`min_lr = 1e-4` is listed as a default, but TrainConfig already sets it
and chapter 04 uses it; the real changes are residual scaling and
`warmup_steps` 100 -> 150.

`build_scheduler` clamps warmup: `warmup = min(cfg.warmup_steps, max(1,
total_steps // 4))`. With 2,441 steps the cap is 610, so 150 is used. The
schedule is free in parameters and almost free in time; scaled init is free in
both.

WSD pays off only when checkpoints from the stable phase are reused. The
stable phase ends at step 1,952, so stopping early gets nearly final
quality; a single final checkpoint costs the same as cosine. Larger runs use
the same warmup-cosine shape and scaled init.

## Check yourself

1. Why scale only `attn.out_proj` and the second MLP linear, not all linears?
2. For 32 layers, what are `resid_scale` and initial weight std?
3. In WSD here, at which steps does lr stay at 1e-3, and over how many steps
   does it decay?

**Answers.** 1. Only those two projections write into the residual stream;
scaling q/k/v or the first MLP layer would shrink internal signals, not the
contribution to `x`. 2. `1 / sqrt(2 * 32) = 1 / 8 =
0.125`, so the weights start at `0.02 * 0.125 = 0.0025`. 3. From step 150 to
step 1,952 (multiplier 1.0), then linearly to 0.1 x lr over the last 488 steps
(`int(2441 * 0.2)`), ending near `min_lr = 1e-4`.
