# Chapter 17: The optimizer

**Diagram:** [open the figure](../diagrams/ch17_optimizer.html)

**Question:** The model, the data and the schedule are fixed. What can the
optimizer itself do about weight decay?

**What changed:** No module code changes. Two Config defaults in
`smalllm/chapters/ch17_optimizer/model.py` (lines 51-53): `no_decay_1d = True`
and `muon_lr = 0.02`. The harness then builds two AdamW parameter groups in
`smalllm/core/optim.py` (`build_optimizer`): every 2-D weight (embeddings,
attention and MLP projections, the output head) is decayed, and every 1-D
parameter (LayerNorm gains, all biases) gets zero decay.

**Why it works:** Weight decay is a prior that pulls weights toward zero. That
is the right prior for a matrix that scales its inputs, and the wrong one for
a bias or a norm gain, where shrinking the parameter just biases the function
toward a constant. Splitting the parameters into groups makes the "decay only
what should be decayed" rule explicit in the optimizer state. The second
experiment keeps this grouping and swaps only the optimizer: `--set
optimizer=muon` runs Muon (Jordan et al. 2024) on the 2-D hidden matrices,
with the embedding, head and 1-D parameters still on AdamW.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8621 |
| Uniform BPB | 3.837 |
| Wall time (s) | 558.5 |
| Train tokens/s | 35806.6 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch17_optimizer
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch17_optimizer --seed 1 --device cuda`.

**What to notice:** 0.8621 is 0.0044 below the 0.8665 baseline, a small move
against the 0.0008 seed std of chapter 04, and the wall time is unchanged
(558.5 s against 556.0 s). This row is the setup; the Muon row on the next
page is where the large effect is.
