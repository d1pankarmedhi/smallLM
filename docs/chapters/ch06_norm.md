# Chapter 06: RMSNorm

**Diagram:** [open the figure](../diagrams/ch06_norm.html)

**Question:** Does normalization need the mean subtraction and the bias?

**What changed:** Every `nn.LayerNorm` becomes `RMSNorm`, in
`smalllm/chapters/ch06_norm/model.py`. The new `RMSNorm` class is at lines
30-44 and divides by the root mean square of the vector, keeping a learned
per-dimension weight and dropping the mean subtraction and the bias. The
three call sites change at lines 98, 100 and 116.

**Why it works:** The job of normalization is to keep the activation scale
predictable from layer to layer. LayerNorm centers and scales; RMSNorm only
rescales, which is cheaper and, in the original paper, just as good. This is
Zhang and Sennrich (2019), and it is the default in Llama, Gemma and Qwen.

**Result:**

| Field | Value |
|---|---|
| Params | 14562769 |
| Val BPB | 0.8681 |
| Uniform BPB | 3.837 |
| Wall time (s) | 571.0 |
| Train tokens/s | 35021.5 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch06_norm --seed 1 --device cuda
```

**What to notice:** 0.8681 BPB is 0.0016 above chapter 04's 0.8665, which is
twice the baseline seed noise of +- 0.0008. At this size removing the
LayerNorm mean and bias did not buy quality; the gain is a simpler, cheaper
layer.
