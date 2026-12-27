# Chapter 18: Precision and speed under the hood

**Diagram:** [open the figure](../diagrams/ch18_precision.html)

**Question:** Training cost is hours of GPU time. Where does the time and
memory go on real hardware, and which changes buy speed without touching math?

**What changed:** In `smalllm/chapters/ch18_precision/model.py` the three
separate `q_proj`, `k_proj`, `v_proj` layers become one `c_attn` matrix of
shape (n_embd, 3 * n_embd) (line 61), split into q, k and v along the last
dimension (line 73): same parameters, one matmul instead of three. Each block
can run through `torch.utils.checkpoint.checkpoint` (line 142) when
`checkpoint_blocks` is set (line 51, default False), which recomputes
activations in backward instead of storing them. `fused_adamw` defaults to
True (line 50). Outside the model the harness runs autocast in float16 on
CUDA, and `--set compile=True` opts into `torch.compile`.

**Why it works:** None of these changes the arithmetic. Fused AdamW updates
parameter, gradient and moments in one kernel; mixed precision halves the
activation footprint and runs matmuls on tensor cores; one fused qkv launch
replaces three. Activation checkpointing trades 20-30% more compute for a
smaller activation footprint, and `torch.compile` stays opt-in.

**Result:**

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.8659 |
| Uniform BPB | 3.837 |
| Wall time (s) | 544.5 |
| Train tokens/s | 36726.5 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch18_precision
```

The recorded row is seed 1 with checkpointing off, from
`smalllm.core.train --chapter ch18_precision --seed 1 --device cuda`.

**What to notice:** 0.8659 sits inside the 0.8665 +- 0.0008 baseline band,
which is the point: same math, same quality. The measured win is speed, 544.5
s against 556.0 s (36726.5 against 35962.8 tokens/s), with peak memory 6956.6
MB against 6987.6 MB because checkpointing was off.
