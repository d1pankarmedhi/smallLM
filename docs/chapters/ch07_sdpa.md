# Chapter 07: Fused scaled dot-product attention

**Diagram:** [open the figure](../diagrams/ch07_sdpa.html)

**Question:** The attention math is unchanged. Can a fused kernel do the same
work faster?

**What changed:** In `smalllm/chapters/ch07_sdpa/model.py`, the manual score
matrix, mask, softmax and value mix become one call:

    out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)

at lines 64-67. The `tril` mask buffer is deleted, because `is_causal=True`
builds the mask inside the kernel. Parameter names and shapes are unchanged,
so a chapter 04 state dict loads straight into this model.

**Why it works:** The hand-written version materializes a (batch, heads, T, T)
score matrix for every layer. A fused kernel (Dao et al. 2022, FlashAttention,
which PyTorch SDPA dispatches to) computes attention in tiles without ever
writing that matrix to memory, so it saves memory and time while doing the
same arithmetic.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8652 |
| Uniform BPB | 3.837 |
| Wall time (s) | 315.8 |
| Train tokens/s | 63324.7 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch07_sdpa --seed 1 --device cuda
```

**What to notice:** 0.8652 BPB is 0.0013 below chapter 04's 0.8665, which is
inside seed noise: the math did not change. The time did: 315.8 s against
556.0 s, and 63324.7 tokens/s against 35962.8, because the score matrix is
never allocated.
