# Chapter 16: Initialization and learning-rate schedule

**Diagram:** [open the figure](../diagrams/ch16_schedule.html)

**Question:** With the architecture and the data fixed, how much of the final
score comes from initialization and from the shape of the learning-rate curve?

**What changed:** In `smalllm/chapters/ch16_schedule/model.py` (lines 120-129)
the two projections that write back into the residual stream, `attn.out_proj`
and the second MLP linear, are multiplied by `1 / sqrt(2 * n_layer)` after
initialization: the scaled residual initialization of the GPT-2 paper. The
training defaults change too (Config, lines 45-46): `warmup_steps = 150` and
`min_lr = 1e-4`. A run-time flag picks the schedule shape: `--set
schedule=wsd` holds a constant rate and decays over the last `wsd_decay_frac`
of the budget instead of following cosine.

**Why it works:** At step 0 a deep residual stack is an identity plus many
small branches. Scaling those branches down keeps the stream near the identity
and the gradients well scaled before any learning has happened. Warmup keeps
the first steps small while Adam's moment estimates fill in, and the decay
phase lowers the noise floor at the end of the budget. WSD is from MiniCPM (Hu
et al. 2024); it only pays off when intermediate checkpoints are reused,
because a single final checkpoint costs the same either way.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8465 |
| Uniform BPB | 3.837 |
| Wall time (s) | 558.2 |
| Train tokens/s | 35822.2 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch16_schedule
```

The recorded row is seed 1 with the default cosine schedule, from
`smalllm.core.train --chapter ch16_schedule --seed 1 --device cuda`.

**What to notice:** 0.8465 is 0.0200 below the 0.8665 baseline with the same
14564945 parameters and about the same wall time (558.2 s against 556.0 s), so
the gain is training recipe, not model size.
