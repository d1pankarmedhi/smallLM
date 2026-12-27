# Chapter 26: Decoding strategies

**Diagram:** [open the figure](../diagrams/ch26_sampling.html)

**Question:** The model's logits are fixed, but the text you get out of them
depends on how you turn logits into tokens. Which knobs exist, and what does
each one do?

**What changed:** In `smalllm/chapters/ch26_sampling/model.py` the model owns
its `generate` method (lines 145-179), so the sampling loop and its knobs live
in the chapter rather than in the harness. The transformer is chapter 04's.
The knobs: temperature (0.0 means greedy argmax), top_k, top_p (the smallest
set of tokens whose probabilities reach p), repetition_penalty (positive
logits are divided and negative ones multiplied for tokens already in the row,
lines 162-168) and eos_id (stop once every row has ended). Filtering of
temperature, top_k and top_p is delegated to
`smalllm.core.sampling.filter_logits`.

**Why it works:** The model gives a distribution over the next token; decoding
is a policy on top of it. Temperature sharpens toward the mode or flattens
toward noise, top_k and top_p cut the long tail that carries most of the
nonsense, and the repetition penalty pushes down tokens already used. This is
the truncation recipe described with nucleus sampling by Holtzman et al.
(2020).

**Result:** Identical to chapter 04 by design (same model, different
generation path), so there is no chapter JSON: this row is not measured yet.
Decoding behaviour per setting is read off the fixed-seed samples, not off
BPB. The chapter 04 row, from
`results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch26_sampling
```

**What to notice:** BPB stays at 0.8665 because sampling is a choice made
after the logits exist and cannot change the loss. Read the fixed-seed samples
at each temperature rather than the training table.
