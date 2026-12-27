# Chapter 17: The optimizer

**Diagram:** [open the figure](../diagrams/ch17_optimizer.html)

**Question:** The model, the data and the schedule are fixed. What can the
optimizer itself do about weight decay?

## First principles

AdamW updates every weight `w` from its gradient using running averages of `g`
and `g^2`, one pair per coordinate. Its step is roughly `lr * m / sqrt(v)`, so
coordinates are normalized by their own gradient size. Decoupled weight decay multiplies every weight by `1 - lr *
weight_decay` each step; with lr 1e-3 and weight_decay 0.1 that factor is
0.9999. Decay is a prior: smaller weights are better unless the data pushes
back.

Chapter 04 uses one AdamW group, so decay applies to every parameter. A 2-D
tensor is a matrix: the token embedding `(50257, 128)`, attention and MLP
projections, the position embedding `(512, 128)`, and the head
`(128, 50257)`. A 1-D tensor is a vector: LayerNorm gains and biases, and
linear biases. The model has 14,504,192 parameters in 2-D tensors and 60,753 in
1-D tensors: a 50,257-entry head bias, 50 vectors of length 128, 8 of length
512.

Decaying a bias or norm gain is different: shrinking a bias pushes the function
toward a constant, and shrinking a norm gain scales down normalized
activations. Setting weight decay to 0 everywhere also turns off decay on the
matrices. The right fix is two groups.

## The idea

Build AdamW with two parameter groups: 2-D weights get the configured decay
(0.1), and 1-D parameters get zero decay. No module code changes; the Config
sets `no_decay_1d = True` and `muon_lr = 0.02`. The second experiment keeps the
grouping and swaps the update rule for hidden matrices: `--set optimizer=muon`
runs Muon (Jordan et al. 2024) on the 2-D hidden matrices, with the embedding,
head and 1-D parameters still on AdamW.

## Step by step

1. Use the chapter 04 model, 14,564,945 parameters, trained 2,441 steps on 20M
   tokens.
2. Split by rank: `p.ndim >= 2` goes to the decay group (14,504,192 params),
   `p.ndim < 2` to the no-decay group (60,753 params).
3. Build `torch.optim.AdamW` with both groups, betas (0.9, 0.95), eps 1e-9,
   `weight_decay = 0.1` on the first and 0.0 on the second.
4. Each step moves every weight by the AdamW update; 2-D weights are then
   multiplied by `1 - lr * 0.1` and 1-D weights are not decayed.
5. Muon changes only grouping: 48 hidden 2-D matrices (1,572,864
   params) go to Muon at `muon_lr = 0.02`; the embedding, position embedding
   and head (12,931,328 params) stay in AdamW decay; 1-D stays in no-decay.

```
for name, p in model.named_parameters():
    if p.ndim >= 2:  decay.append(p)      # 14,504,192 params
    else:            no_decay.append(p)   #    60,753 params
```

## What changed in the code

`smalllm/chapters/ch17_optimizer/model.py`, Config lines 52-53: `no_decay_1d
= True` and `muon_lr = 0.02`. No module code changes. The grouping lives in
`smalllm/core/optim.py`, `build_optimizer` lines 100-118 for the Muon path and
lines 120-130 for the AdamW two-group path. Parameter count is unchanged at
14,564,945.

## Result

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8621 |
| Uniform BPB | 3.837 |
| Wall time (s) | 558.5 |
| Train tokens/s | 35806.6 |
| Device | Tesla T4 |

0.8621 is 0.0044 below the 0.8665 baseline, a small move. It is above the
0.0008 seed std, but this is one seed against a three-seed mean, and smaller
than the 0.0286 SwiGLU gain in chapter 08 or the 0.0200 schedule gain in
chapter 16. Parameter count (14,564,945) and wall time (558.5 s against
556.0 s) are unchanged, so the move comes from the decay rule alone. What
should change the reader's mind: repeated seeds, or a longer training budget.
This row is the setup; the Muon page shows the large effect.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch17_optimizer
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch17_optimizer --seed 1 --device cuda`.

## What to notice

The no-decay group is only 0.4% of the parameters (60,753 of 14,564,945), yet
it holds every norm gain and bias. Decay on those vectors changes what the
normalized activations and logits are allowed to be. Grouping makes the rule
explicit in the optimizer state.

`no_decay_1d` and `optimizer` are training-time switches; the forward pass,
shapes and parameter count never change. One row costs the same 558 s and 20M
tokens.

`muon_lr = 0.02` sits in the model Config because one object drives the
harness; it matters only when `--set optimizer=muon` is passed.

## Check yourself

1. Why should LayerNorm gains and biases not be weight-decayed?
2. How many parameters are in the no-decay group, and what are they?
3. If you set `weight_decay = 0` for the whole model instead of grouping, what
   would you lose?

**Answers.** 1. Weight decay is a prior that smaller weights generalize
better; for a bias or norm gain, zero means a constant offset or zero scale,
so pulling them to zero biases the function. 2. 60,753: the 50,257-entry head
bias, 34 LayerNorm vectors of length 128, 16 attention-output and MLP-output
biases of length 128, and 8 first-MLP-layer biases of length 512. 3. You would
lose decay on all 2-D weights and the regularization it provides.
