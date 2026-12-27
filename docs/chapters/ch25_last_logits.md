# Chapter 25: The output head on the last position only

**Diagram:** [open the figure](../diagrams/ch25_last_logits.html)

**Question:** In the naive generation loop the model projects all T positions
through the output head and then throws away every row except the last one.
How much work is that, and which part of the model is doing it?

**What changed:** `smalllm/chapters/ch25_last_logits/model.py` splits the
forward pass. `forward_hidden` (lines 120-129) stops after the blocks and the
final LayerNorm and returns the hidden states. `forward` (lines 131-138) adds
the output head exactly as before, so training and the loss are unchanged.
`generate` (lines 141-166) calls `forward_hidden`, keeps `hidden[:, -1:, :]`
and runs `self.lm_head` on that single position only.

**Why it works:** With the default config (n_embd 128, vocab 50257, 8 layers)
the output head matmul is 128 * 50257, about 6.43M multiply-adds per position,
while the whole transformer body is about 1.57M. The head is the bulk of the
forward pass, and generating one token projects 512 positions to keep one row,
discarding 511 of every 512, about 99.8% of the head work. Projecting only the
last hidden position removes that waste without changing any logit.

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
The gain is speed, measured by the generation path
(`scripts/bench_generation.py`, `results/inference_bench.json`), not by BPB.
The chapter 04 row, from `results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch25_last_logits
```

**What to notice:** Again 0.8665, because the model and weights are chapter
04's; the saving is per-token latency and it lives in the benchmark. The
lesson is where the time goes: the vocabulary projection, not attention,
dominates this model's forward pass.
