# Chapter 08: SwiGLU

**Diagram:** [open the figure](../diagrams/ch08_swiglu.html)

**Question:** Can a gated MLP beat a plain ReLU MLP at the same parameter
count?

**What changed:** The 4x ReLU MLP becomes SwiGLU, in
`smalllm/chapters/ch08_swiglu/model.py`. `swiglu_hidden` (lines 30-33) picks
the hidden width, and `SwiGLU` (lines 79-89) computes

    down(silu(gate(x)) * up(x))

from three bias-free projections (lines 83-85), and the block uses it at line
98.

**Why it works:** A gate is an input-dependent multiplier, so one feature can
switch another on or off instead of meeting a fixed ReLU threshold. That is
the GLU family of Shazeer (2020), "GLU Variants Improve Transformer". To keep
the parameter count fair, the width is matched to the baseline: the ReLU MLP
has 8 * n_embd^2 weights and SwiGLU has 3 * n_embd * h, so h = 344 at n_embd
128 against the baseline's 512.

**Result:**

| Field | Value |
|---|---|
| Params | 14568017 |
| Val BPB | 0.8379 |
| Uniform BPB | 3.837 |
| Wall time (s) | 562.2 |
| Train tokens/s | 35567.3 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch08_swiglu --seed 1 --device cuda
```

**What to notice:** 0.8379 BPB is 0.0286 below chapter 04's 0.8665 at almost
the same parameter count, 14568017 against 14564945. The change is a clear
win at this size.
