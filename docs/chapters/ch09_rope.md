# Chapter 09: Rotary position embeddings (RoPE)

**Diagram:** [open the figure](../diagrams/ch09_rope.html)

**Question:** Does position have to be a learned vector added to the input?

**What changed:** The learned position embedding table is deleted, and RoPE
is applied to queries and keys inside each head, in
`smalllm/chapters/ch09_rope/model.py`. `build_rope_tables` (lines 38-49)
precomputes cos and sin, `rotate_half` (lines 51-55) rotates adjacent channel
pairs, `apply_rope` (lines 80-88) is called on q and k at lines 97-98. Values
are not rotated. The tables are non-persistent buffers (lines 76-78), so they
are not parameters.

**Why it works:** Rotating by an angle that grows with the token index makes
the dot product of two rotated vectors depend only on the angle difference,
so attention sees relative distance instead of an absolute slot. That is Su
et al. (2021), "RoFormer", and it is why the parameter count drops by 65,536
against chapter 04.

**Result:**

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.7999 |
| Uniform BPB | 3.837 |
| Wall time (s) | 566.7 |
| Train tokens/s | 35284.8 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch09_rope --seed 1 --device cuda
```

**What to notice:** 0.7999 BPB is 0.0666 below chapter 04's 0.8665, the
largest single-change gain up to this chapter, with slightly fewer parameters
(14499409).
