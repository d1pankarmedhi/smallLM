# Chapter 04: The transformer baseline

**Diagram:** [open the figure](../diagrams/ch04_transformer.html)

**Question:** What does a complete small GPT-2 look like, and what does it
score?

**What changed:** The baseline every later chapter changes, in
`smalllm/chapters/ch04_transformer/model.py`: `n_embd = 128`, `n_head = 8`,
`n_layer = 8` (Config, lines 21-28), multi-head causal attention (lines
31-62), a 4x ReLU MLP (line 64), pre-norm residual blocks (line 78), a final
LayerNorm, and an untied output head with a bias (line 100). The untied head
and its bias are exactly what chapter 05 removes.

**Why it works:** Each block adds two sublayers, attention to mix across
positions and an MLP to transform each position, and residual connections let
depth train. LayerNorm keeps activations at a usable scale. This is the
decoder-only transformer from Vaswani et al. (2017) as used by GPT-2 (Radford
et al. 2019), in miniature.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (mean over 3 seeds) | 0.8665 |
| Val BPB std | 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Train tokens/s | 35962.8 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch04_transformer --seed 1 --device cuda
```

The row above averages seeds 1, 2 and 3, recorded with
`python scripts/run_chapters.py --chapters ch04_transformer --seeds 1,2,3`.

**What to notice:** 0.8665 BPB is the reference every later chapter is
compared against, with a seed noise of +- 0.0008.
