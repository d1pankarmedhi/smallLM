# Chapter 05: Weight tying

**Diagram:** [open the figure](../diagrams/ch05_tying.html)

## First principles

Two learned matrices touch every token id. The input embedding
`token_embedding` has shape `(50257, 128)`: row t is the vector for token t
when it enters the model. The output head `lm_head` has shape `(50257, 128)`
plus a bias of 50,257 values: row t scores token t as the next prediction.
Kept separate, the head alone costs 6,432,896 weights plus 50,257 biases:
6,483,153 of the 14,564,945 parameters, or 44.5 percent.

The input and output vocabularies are the same 50,257 tokens, so both encode
the same objects. Tying them makes one vector do both jobs: input lookup reads
row t, and the output logit is the dot product of the final hidden vector
with that same row. The bias is dropped so the whole head is shared. This is
Press and Wolf (2017), and it is what GPT-2 and nanoGPT do.

## The idea

One change against chapter 04: drop the output-head bias and assign
`lm_head.weight = token_embedding.weight`. Both names point at the same
Parameter, so the embedding matrix is counted and trained once, and gradients
from input lookup and output projection accumulate in it. The transformer is
otherwise unchanged: `n_layer = 8`, `n_head = 8`, `n_embd = 128`,
`context_size = 512`. Tying cuts the count from 14,564,945 to 8,081,792 and
regularizes rare tokens, whose input and output vectors train together.

## Step by step

1. Build the same model as chapter 04. `token_embedding` has shape
   `(50257, 128)`.
2. Create `lm_head` as `nn.Linear(128, 50257, bias=False)` (line 107). It has
   a weight of shape `(50257, 128)` and no bias.
3. Initialize both modules with the shared init at line 108.
4. Assign `self.lm_head.weight = self.token_embedding.weight` at line 112.
   Both attributes now reference the same Parameter. The parameter count
   drops by the head weight 6,432,896 and its bias 50,257, a total of
   6,483,153.
5. Forward as before: ids -> embedding -> 8 blocks -> final LayerNorm ->
   `lm_head`. For token t, input vector and output row are the same 128
   numbers.

    head = Linear(n_embd, vocab_size, bias=False)   # (50257, 128), no bias
    head.weight = token_embedding.weight            # same Parameter object
    logits = h @ head.weight.T                      # no + bias

## What changed in the code

`smalllm/chapters/ch05_tying/model.py` is chapter 04 with two edits. Line 107
adds `bias=False` to `lm_head`; line 112 assigns the embedding weight to the
head. `Config` (lines 28-34) keeps the baseline values, and the rest of the
file matches chapter 04, including the 8 pre-norm blocks and final LayerNorm.
The docstring (lines 8-12) records the reinvestment option: at `n_layer = 40`
the model has 14,414,208 parameters and at `n_layer = 41` it has 14,612,096,
the closest match to the untied 14,564,945. The default keeps `n_layer = 8`.

## Result

| Field | Value |
|---|---|
| Params | 8081792 |
| Val BPB | 0.8571 |
| Uniform BPB | 3.837 |
| Wall time (s) | 533.8 |
| Train tokens/s | 37460.5 |
| Device | Tesla T4 |

0.8571 BPB is 0.0094 below chapter 04's 0.8665 with 8,081,792 parameters
instead of 14,564,945. It is a single seed (seed 1), while the baseline uses
3 seeds with std 0.0008; the gap is larger than the baseline noise, though
one run cannot separate seed variation from the change. Spending the freed
parameters on more layers is a separate experiment. A parameter-matched test
at `n_layer = 41` or a multi-seed run is the next check.

## Run it

```sh
python -m smalllm.core.train --chapter ch05_tying --seed 1 --device cuda
```

## What to notice

The default does not reinvest the saved parameters. Tying frees 6,483,153
parameters while keeping 8 layers, so the result table measures tying at
smaller size, not equal parameter count. The docstring's `n_layer = 41` is
the closest equal-size design.

Tying regularizes rare tokens through shared gradients: a token that appears
once gets one embedding vector updated both when read as input and when
scored as next token. The 0.8571 BPB is consistent with that, though this run
does not isolate rare-token effects.

The saving is in the vocabulary, not the blocks: blocks cost 197,888 each,
while the head and its bias cost 6,483,153. The bias is removed so nothing
per-token remains outside the shared matrix.

## Paper

Press and Wolf (2017), "Using the Output Embedding to Improve Language
Models", https://arxiv.org/abs/1608.05859, showed that the topmost output weight
matrix of a language model is itself a usable word embedding and recommended
tying the input and output matrices. In their Penn Treebank table the small
model with tying uses 2.65M parameters instead of 4.65M, while validation
perplexity falls from 120.7 to 117.5 and test perplexity from 114.5 to 112.4;
the abstract also reports that tying can cut the size of neural translation
models to less than half without harming performance. Inan, Khosravi and Socher (2017), "Tying Word
Vectors and Word Classifiers: A Loss Framework for Language Modeling",
https://arxiv.org/abs/1611.01462, derive the same tying from a loss framework
and report state-of-the-art Penn Treebank perplexity across several network
sizes.

**Paper figure:** [open the figure](../diagrams/ch05_tying_paper.html)

The figure shows one shared 50,257 x 128 matrix serving both paths: token ids
read rows as lookups, hidden states dot against the same rows to score the next
token, and gradients from the lookup and output paths add into the same rows.
The chapter code implements this at line 112 with
`self.lm_head.weight = self.token_embedding.weight`, after dropping the head
bias at line 107; the parameter count falls from 14,564,945 to 8,081,792 and
the single measured run scores 0.8571 BPB.
