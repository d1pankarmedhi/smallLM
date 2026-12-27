# Chapter 02: The fixed-window MLP

**Diagram:** [open the figure](../diagrams/ch02_mlp.html)

**Question:** Can a neural network predict the next token from a fixed window
of previous tokens, with no attention at all?

**What changed:** The first neural model, in
`smalllm/chapters/ch02_mlp/model.py`. `MLPLanguageModel` (line 32) embeds
every token (line 39), slides a window of `context_size = 64` embeddings over
the sequence with `unfold` (line 72), flattens each window into one vector,
and runs it through `fc1` (line 41), ReLU, and `fc2` (line 42) to get
vocabulary scores. There is no attention, no residual path, and no
normalization layer.

**Why it works:** This is the model of Bengio et al. (2003), "A Neural
Probabilistic Language Model". Learned embeddings let similar tokens share
statistics, and the MLP can learn any function of the whole window. Because
the window is concatenated in fixed slot order, the model must learn a
separate job for each slot, and it cannot look past 64 tokens. That limit is
the lesson here.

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
python -m smalllm.core.train --chapter ch02_mlp --seed 1 --device cuda
```

**What to notice:** This chapter is not measured yet, so there is no number
to compare with chapter 04's 0.8665 BPB.
