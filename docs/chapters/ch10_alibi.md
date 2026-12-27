# Chapter 10: ALiBi

**Diagram:** [open the figure](../diagrams/ch10_alibi.html)

**Question:** Can a fixed distance penalty replace learned position
embeddings entirely?

**What changed:** Learned position embeddings are removed and a bias is added
to the attention scores, in `smalllm/chapters/ch10_alibi/model.py`.
`alibi_slopes` (lines 25-28) sets one penalty slope per head,
`bias[i, j] = -m_h * (i - j)` is built as a buffer (lines 58-67) and added to
the scores at line 77 before masking and softmax. Position enters nowhere
else: line 138 is just the token embedding.

**Why it works:** In each head the penalty grows linearly with the distance
between query and key, so nearby tokens are favoured and distant ones fade.
Because the bias depends only on relative distance and not on an absolute
index, it can extrapolate past the training length. This is Press et al.
(2022), "Train Short, Test Long".

**Result:**

| Field | Value |
|---|---|
| Params | 14499409 |
| Val BPB | 0.8837 |
| Uniform BPB | 3.837 |
| Wall time (s) | 648.6 |
| Train tokens/s | 30829.4 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch10_alibi --seed 1 --device cuda
```

**What to notice:** 0.8837 BPB is 0.0172 above chapter 04's 0.8665, so on a
512-token window the fixed prior loses to learned positions. It also ran
slower: 648.6 s against 556.0 s.
