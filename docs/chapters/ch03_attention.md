# Chapter 03: Single-head causal attention

**Diagram:** [open the figure](../diagrams/ch03_attention.html)

**Question:** Can the model choose what to read from its history instead of
using fixed slots?

**What changed:** In place of the concatenated window of chapter 02, this
model (`smalllm/chapters/ch03_attention/model.py`) forms a query, key, and
value per position (lines 37-40), scores every earlier position with their
dot product (line 57), masks the future with `tril` (line 58), softmaxes the
scores (line 60) and mixes the value vectors (line 62). One head, no residual
path, no LayerNorm, no feed-forward block: just token plus position
embeddings (lines 70-71), one attention mix, and a linear head (line 73).

**Why it works:** Attention weights depend on the content of the tokens, not
on their slot. A query vector asks a question and every key answers how
relevant it is, so the mix changes with the input, which is what chapter 02
cannot do. The causal mask keeps position i from reading any position j > i,
so training matches next-token prediction. The idea comes from the attention
mechanism of Bahdanau et al. (2015) and the transformer of Vaswani et al.
(2017).

**Result:**

| Field | Value |
|---|---|
| Params | not measured yet |
| Val BPB | not measured yet |
| Uniform BPB | not measured yet |
| Wall time | not measured yet |
| Device | not measured yet |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch03_attention --seed 1 --device cuda
```

**What to notice:** This chapter is not measured yet, so there is no number
to compare with chapter 04's 0.8665 BPB.
