# Chapter 12: Width versus depth

**Diagram:** [open the figure](../diagrams/ch12_shape.html)

**Question:** At a fixed parameter count, is it better to be wide or deep?

**What changed:** Same code as chapter 04, only the config changes, in
`smalllm/chapters/ch12_shape/model.py`: `n_embd = 96` (line 23) instead of
128 and `n_layer = 43` (line 25) instead of 8, at a matching 14545681
parameters.

**Why it works:** A narrow layer holds less but there are more of them, so
the same parameters buy more sequential steps of computation. Depth gives
more non-linear steps per parameter, which helps at small scale (MobileLLM,
Liu et al. 2024), but each layer is a serial dependency, so the model is
slower to train and needs more steps to fit.

**Result:**

| Field | Value |
|---|---|
| Params | 14545681 |
| Val BPB | 0.8112 |
| Uniform BPB | 3.837 |
| Wall time (s) | 2035.8 |
| Train tokens/s | 9822.4 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch12_shape --seed 1 --device cuda --set batch_size=8
```

`--set batch_size=8` is required: at batch 16 the 43-layer model ran out of
memory on a T4. Half the batch size means twice the steps for the same 20M
token budget (4882 steps), which is why the wall time is larger.

**What to notice:** 0.8112 BPB is 0.0553 below chapter 04's 0.8665, so the
deep thin shape wins on quality. The cost is speed: 2035.8 s against 556.0 s,
and 9822.4 tokens/s against 35962.8.
