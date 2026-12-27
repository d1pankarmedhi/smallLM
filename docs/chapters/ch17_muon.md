# Chapter 17b: Muon optimizer

**Diagram:** [open the figure](../diagrams/ch17_muon.html)

## First principles

A 2-D weight matrix `W` of shape `(d_out, d_in)` acts as a linear map: it takes
an input vector `x` of length `d_in` and produces `W x` of length `d_out`; its
gradient `G` has the same shape. AdamW treats each entry as an independent
scalar with its own running mean and variance, ignoring matrix structure.

The matrix view is the singular value decomposition `G = U S V^T`; its
singular values say how strongly the gradient stretches each direction. Muon
replaces `G` with the nearest orthogonal matrix `U V^T`, so every singular
value is 1: an equal-size step in every direction. An SVD every step is
expensive, so the code runs 5 Newton-Schulz iterations. Muon is from Jordan
et al. (2024).

The embedding `(50257, 128)` is a lookup table and the head maps to 50,257
logits; both stay on AdamW with every 1-D parameter.

## The idea

One flag, `--set optimizer=muon`, on the unchanged chapter 17 model. For the
2-D hidden matrices, track a momentum buffer, form the Nesterov update,
orthogonalize with Newton-Schulz, scale for rectangular shapes, and step with
`muon_lr = 0.02`. The embedding, output head, position embedding and 1-D
parameters stay on AdamW.

## Step by step

1. Group parameters: Muon gets 48 hidden 2-D matrices (1,572,864 params);
   AdamW decay gets embeddings and head (12,931,328 params); no-decay gets 59
   1-D tensors (60,753 params).
2. For each Muon matrix, `buf = 0.95 * buf + G`; the Nesterov update is
   `G + 0.95 * buf`.
3. `newton_schulz`: transpose if rows > cols, divide by the Frobenius norm plus
   1e-7, run 5 iterations, transpose back.
4. Scale by `sqrt(max(1, rows / cols))`: 1 for 128 x 128 and 128 x 512, 2 for
   512 x 128. Step: `W -= 0.02 * scale * update`.
5. Decay in `MuonAdamW.step`: `W *= 1 - lr * wd` with the group lr, so hidden
   matrices decay by 0.998 per step and AdamW weights by 0.9999.
6. AdamW handles the rest; budget stays 20M tokens, 2,441 steps.

```
buf    = 0.95 * buf + G
update = G + 0.95 * buf                 # Nesterov momentum
x      = update / (||update|| + 1e-7)   # transpose if rows > cols
for _ in range(5):
    A = x @ x.T
    x = 3.4445 * x + (-4.775 * A + 2.0315 * A @ A) @ x
x      = x.T if transposed else x       # transpose back
W     -= 0.02 * sqrt(max(1, rows / cols)) * x
```

## What changed in the code

In `smalllm/core/optim.py`: `newton_schulz` lines 8-22, `MuonAdamW.step` lines
54-93 for momentum, orthogonalization, rectangular scale and decay, and
`build_optimizer` lines 100-118 for the three groups. `muon_lr = 0.02` is at
`smalllm/chapters/ch17_optimizer/model.py` line 53. Model code and parameter
count are unchanged.

## Result

From `results/ch17_muon.json` (seed 1):

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.7679 |
| Uniform BPB | 3.837 |
| Wall time (s) | 653.1 |
| Train tokens/s | 30617.5 |
| Device | Tesla T4 |

0.7679 is the lowest measured row so far: 0.0986 below the 0.8665 baseline,
0.0942 below the chapter 17 decay-only row, and 0.0247 below the 0.7926 modern
stack, at 14,564,945 parameters. The gap exceeds the 0.0008 seed std, though
this is one seed. It costs time: 653.1 s against 556.0 s and
30,617.5 tokens/s against 35,962.8, because 5 Newton-Schulz iterations run on
48 matrices every step. What should change the reader's mind: repeated seeds,
or a matched wall-clock run where AdamW gets the extra 97.1 s. The Muon row
also changes effective decay on hidden matrices (step 5), so it is not a pure
update swap.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch17_optimizer --set optimizer=muon
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch17_optimizer --seed 1 --device cuda --set optimizer=muon`.

## What to notice

Muon applies only to dense linear maps, 1,572,864 parameters here (48
tensors). The embedding, position embedding, head (12,931,328 params)
and all 1-D parameters stay on AdamW; `build_optimizer` enforces this with the
`_is_embedding_or_head` name check and `p.ndim >= 2`.

The decay caveat is easy to miss: `MuonAdamW.step` applies `p.mul_(1 - lr *
wd)` with the group lr, so hidden matrices decay by 0.998 per step at lr 0.02
and wd 0.1, AdamW groups by 0.9999 at lr 0.001. The 0.7679 mixes the
orthogonalized update with stronger decay.

The cost is compute, not memory: peak memory is 6,982.3 MB against 6,987.6 MB.
`muon_lr = 0.02` is 20x the AdamW lr because orthogonalizing removes gradient
magnitude. Muon and the modern stack have no combined row.

## Paper

Jordan (2024), "Muon: An optimizer for hidden layers in neural networks",
https://kellerjordan.github.io/posts/muon/ (published December 8, 2024).
Defines Muon as SGD-momentum on 2-D hidden matrices with the update
orthogonalized by five Newton-Schulz iterations, and says scalar and vector
parameters plus the input and output layers should stay on a standard method
such as AdamW. The writeup reports speed records on NanoGPT and CIFAR-10
speedrunning and a 1.5B-parameter comparison against AdamW; it gives no measured
result for this 14.6M model, so the 0.7679 BPB is this chapter's own row.

Liu et al. (2025), "Muon is Scalable for LLM Training",
https://arxiv.org/abs/2502.16982. Adds weight decay to Muon and rescales each
matrix update by `sqrt(max(A, B))` to keep update RMS consistent across shapes,
noting that Jordan's original `sqrt(max(1, A / B))` is equivalent up to a
global scale. Scaling-law experiments report about 2x computational efficiency
over AdamW in compute-optimal training. `newton_schulz` and the
`scale = max(1, rows / cols) ** 0.5` line follow these two sources.

Bernstein and Newhouse (2024), "Modular Duality in Deep Learning",
https://arxiv.org/abs/2410.21265. Gives a duality-map theory for training
algorithms and derives GPU-friendly rectangular Newton-Schulz iterations for
Linear and Conv2D layers; the Muon writeup cites it among the sources for the
Newton-Schulz step.

**Paper figure:** [open the figure](../diagrams/ch17_muon_paper.html)

The top row is the pipeline in `MuonAdamW.step`: momentum
`buf = 0.95 * buf + G`, the Nesterov mix `G + 0.95 * buf`, five Newton-Schulz
steps that drive the singular values to 1, the rectangular scale
`sqrt(max(1, rows / cols))`, and a step at `muon_lr = 0.02`. The bars on the
lower left sketch what orthogonalization does to the singular spectrum, and the
lower right splits the 14,564,945 parameters into the Muon group (48 matrices,
1,572,864 params) and the AdamW group (embedding, head, and 1-D); the measured
run reaches 0.7679 BPB in 653.1 s at 30,617.5 tokens/s.
