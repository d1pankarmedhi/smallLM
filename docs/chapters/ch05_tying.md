# Chapter 05: Weight tying

**Diagram:** [open the figure](../diagrams/ch05_tying.html)

**Question:** The vocabulary is 50,257 tokens wide. How much of the model is
just that one matrix?

**What changed:** One change against chapter 04, in
`smalllm/chapters/ch05_tying/model.py`: the output head has no bias
(line 107) and then shares its weight matrix with the token embedding
(line 112):

    self.lm_head.weight = self.token_embedding.weight

Both names now point at the same Parameter object, which removes 6,483,153
parameters from the count.

**Why it works:** A token has one learned vector, and the same vector makes
sense as the input lookup and as the output scoring row. Tying halves the
vocabulary parameters and regularizes rare tokens, whose input and output
vectors now train together. This is Press and Wolf (2017), and it is what
GPT-2 and nanoGPT actually do.

**Result:**

| Field | Value |
|---|---|
| Params | 8081792 |
| Val BPB | 0.8571 |
| Uniform BPB | 3.837 |
| Wall time (s) | 533.8 |
| Train tokens/s | 37460.5 |
| Device | Tesla T4 |

**Run it:**

```sh
python -m smalllm.core.train --chapter ch05_tying --seed 1 --device cuda
```

**What to notice:** 0.8571 BPB is 0.0094 below chapter 04's 0.8665, with
8081792 parameters instead of 14564945. The default here keeps the chapter 04
depth, so the saving is mostly parameters; the docstring notes that spending
the freed budget on more layers is a separate choice.
