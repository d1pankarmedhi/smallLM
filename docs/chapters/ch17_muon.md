# Chapter 17b: Muon optimizer

**Diagram:** [open the figure](../diagrams/ch17_muon.html)

**Question:** AdamW updates each weight independently. Can a different update
rule train the same chapter 17 model better at the same token budget?

**What changed:** One run-time flag, `--set optimizer=muon`, on the unchanged
chapter 17 model. The implementation lives in `smalllm/core/optim.py`:
`newton_schulz` (lines 8-22) orthogonalizes a 2-D gradient, `MuonAdamW.step`
(lines 54-93) takes a momentum-smoothed gradient, orthogonalizes it with
Newton-Schulz, and steps with that, and `build_optimizer` (lines 100-118) puts
the 2-D hidden matrices in the Muon group while the embedding, the output head
and every 1-D parameter stay on AdamW.

**Why it works:** A 2-D weight is a linear map, so the shape of its update
matters more than each coordinate. Flattening the gradient's singular value
spectrum with a few Newton-Schulz steps makes the update a roughly orthogonal
step of equal size in every direction, and the non-square scale factor `max(1,
rows/cols) ** 0.5` corrects for rectangular matrices. That is Muon (Jordan et
al. 2024): a hidden-matrix optimizer paired with AdamW for embeddings, heads
and 1-D parameters.

**Result:** from `results/ch17_muon.json` (seed 1)

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB | 0.7679 |
| Uniform BPB | 3.837 |
| Wall time (s) | 653.1 |
| Train tokens/s | 30617.5 |
| Device | Tesla T4 |

**Run it:**

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch17_optimizer --set optimizer=muon
```

The recorded row is seed 1, from
`smalllm.core.train --chapter ch17_optimizer --seed 1 --device cuda --set optimizer=muon`.

**What to notice:** 0.7679 is the lowest measured row so far, 0.0986 below the
0.8665 baseline and below the 0.7926 modern stack. It costs time: 653.1 s
against 556.0 s and 30617.5 tokens/s against 35962.8, because the
Newton-Schulz iterations add work to every step on the 2-D matrices.
