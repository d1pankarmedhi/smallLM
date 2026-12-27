# Chapter 14: Latent KV cache (MLA)

**Diagram:** [open the figure](../diagrams/ch14_mla.html)

**Question:** Once attention keys and values are cached (chapter 23), the
cache stores K and V for every head of every token: 2 * n_embd = 256 numbers
per token per layer with the default config. How far can that be compressed?

**What changed:** In `smalllm/chapters/ch14_mla/model.py`, `kv_latent = 64`
(Config, line 34) and three projections in the attention block: `kv_down`
(line 45), `k_up` (line 46) and `v_up` (line 47). The forward pass (lines
58-72) computes one latent `c_kv = self.kv_down(x)` per token and rebuilds k
and v from it. Nothing else differs from chapter 04, including the learned
absolute position embeddings.

**Why it works:** Each token stores only the 64-number latent instead of a
256-number pair of key and value vectors, a 4x smaller cache per token per
layer. K and V are reconstructed on demand by two up-projections, so the
memory saving is paid for with extra matrix multiplies on every step. This is
the teaching form of DeepSeek-V2's Multi-head Latent Attention (2024), without
the decoupled RoPE and per-head ranks of the full method.

**Result:**

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.9136 |
| Uniform BPB | 3.837 |
| Wall time (s) | 557.0 |
| Train tokens/s | 35904.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch14_mla
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch14_mla --seed 1 --device cuda`.

**What to notice:** 0.9136 is about 0.047 above the 0.8665 baseline at the
same token budget, while the per-token cache shrinks 4x. At this size the
latent bottleneck costs quality, and that cost is the honest part of the
trade.
