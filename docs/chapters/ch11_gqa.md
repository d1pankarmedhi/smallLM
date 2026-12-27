# Chapter 11: Grouped-query attention (GQA)

**Diagram:** [open the figure](../diagrams/ch11_gqa.html)

**Question:** Does every query head need its own key and value head?

**What changed:** Multi-head attention gets fewer key/value heads, in
`smalllm/chapters/ch11_gqa/model.py`: `n_kv_head = 2` (line 41) against
`n_head = 8`. The key and value projections shrink to `n_kv_head * head_dim`
outputs (lines 58-59), the tensors are viewed with `n_kv_head` heads (lines
72-73) and repeated across each group of query heads (lines 77-79). The
attention math after that is unchanged.

**Why it works:** Four query heads share each key/value head, so at inference
the KV cache shrinks by 8 / 2 = 4 and attention has fewer weights. The repeat
only exists for the matrix product; only the `n_kv_head` heads would ever be
cached. This is Ainslie et al. (2023), and `n_kv_head = 1` is multi-query
attention.

**Result:**

| Field | Value |
|---|---|
| Params | 14368337 |
| Val BPB | 0.8826 |
| Uniform BPB | 3.837 |
| Wall time (s) | 553.8 |
| Train tokens/s | 36106.4 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch11_gqa --seed 1 --device cuda
```

**What to notice:** 0.8826 BPB is 0.0161 above chapter 04's 0.8665, with
14368337 parameters against 14564945. The saving this chapter is about is the
KV cache, not the training score.
