# Chapter 25: The output head on the last position only

**Diagram:** [open the figure](../diagrams/ch25_last_logits.html)

**Question:** In the naive generation loop the model projects all T positions
through the output head and then throws away every row except the last one.
How much work is that, and which part of the model is doing it?

## First principles

A token is an integer id from the 50257-token vocabulary. An embedding turns
each id into 128 numbers, and a position embedding does the same for its index
in the window. Adding them gives shape `(B, T, 128)`. The 8 blocks and a final
LayerNorm keep that shape and output the hidden states. The output head
`lm_head` has weight shape `(50257, 128)` and a 50257 bias; it maps each
hidden vector to 50257 logits, which softmax turns into probabilities. Of the
model's 14,564,945 parameters, 6,483,153 sit in the head.

Only the last position's logits predict the next token, yet the naive loop
projects all T rows and keeps `logits[:, -1, :]`. At T=512 that throws away
511 of 512 rows, 99.8% of the head's work. The head also costs the most:
128 x 50257 = 6,432,896 (about 6.43M) multiply-adds per position, against
196,608 per block (four attention projections plus two MLP matrices) and 1,572,864 (about 1.57M) for 8 blocks, 80.4% of the per-position
forward.

## The idea

Split the forward pass before the output head. `forward_hidden` runs
embeddings, blocks and final LayerNorm, returning `(B, T, 128)`. `forward`
calls it then `lm_head`, so training and loss stay as before. `generate` calls
`forward_hidden`, slices `hidden[:, -1:, :]` to `(B, 1, 128)`, and projects
only that row. The head acts per position, so this row equals the last row of
a full projection.

## Step by step

1. `generate` trims `idx` of shape `(B, T)` to the last 512 tokens.
2. `forward_hidden` adds token and position embeddings, runs the 8 blocks and
   `ln_f`, and returns `(B, T, 128)`.
3. `generate` takes `hidden[:, -1:, :]`, shape `(B, 1, 128)`, instead of 512
   rows.
4. `lm_head` maps it to `(B, 1, 50257)`; `[:, -1, :]` gives `(B, 50257)`.
5. `filter_logits` applies temperature, top-k, top-p and softmax;
   `torch.multinomial` draws one token per row, which is appended.

```
window = idx[:, -context_size:]
hidden = forward_hidden(window)      # (B, T, 128)
last = hidden[:, -1:, :]             # (B, 1, 128)
logits = lm_head(last)[:, -1, :]     # (B, 50257)
probs = filter_logits(logits, ...)
idx_next = torch.multinomial(probs, num_samples=1)
idx = torch.cat([idx, idx_next], dim=1)
```

At T=512 the head does 6,432,896 multiply-adds per generated token instead of
512 x 6,432,896 = 3,293,642,752.

## What changed in the code

In `smalllm/chapters/ch25_last_logits/model.py`, `forward_hidden` (lines
120-129) holds the body that used to sit inside `forward`. `forward` (lines
131-138) calls it and applies `self.lm_head`, keeping the all-position output
and the same loss. `generate` (lines 141-166) calls `forward_hidden`, slices
`hidden[:, -1:, :]`, projects that row and samples. The config (lines 30-36)
is chapter 04's: vocab 50257, context 512, width 128, 8 heads, 8 layers.
Parameter names match, so chapter 04 checkpoints load here. `generate`
switches to eval and restores the prior mode in a `finally` block.

## Result

Identical to chapter 04 by design (same model, different generation path), so
there is no chapter JSON: this row is not measured yet. The gain is speed,
measured by the generation path (`scripts/bench_generation.py`,
`results/inference_bench.json`), not by BPB. The chapter 04 row, from
`results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

This chapter has no training row of its own; 0.8665 is chapter 04's. On the
inference benchmark (CPU, 2 layers,
width 64, context 128, random weights, batch 1, greedy, 100 new tokens) the
naive loop takes 8.0851 ms per token (123.68 tokens/s) and this chapter
4.7404 ms per token (210.95 tokens/s), with matching tokens. BPB cannot show
this change; the benchmark row is the evidence.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch25_last_logits
```

## What to notice

This is an inference optimization only; training and BPB evaluation need all
T positions because cross-entropy compares every prediction with its
target. The head dominates because vocabulary 50257 is large against width
128; a wider model with a smaller vocabulary has a smaller share.
Chapter 23's KV cache takes 4.4249 ms per token on the same benchmark, faster
than 4.7404 ms here, because it removes repeated body work while this removes
repeated head work; the two combine.

## Check yourself

1. Why is keeping only the last head row safe, and how much head work does it
   skip at context_size 512?
2. If vocab_size were 8192 with width 128 and 8 blocks, what share of the
   per-position forward multiply-adds would the head be?
3. Does this change the loss on a training batch? Why or why not?

**Answers.** The head applies independently per position, so position T-1
gives the same logits whether or not other rows are projected; at T=512 the
loop discards 511 of 512 rows, 99.8% of head work. The head costs
128 x 8192 = 1,048,576 against a body of 1,572,864, so 1,048,576 / 2,621,440
= 40% of the total. No: `forward` still projects all T positions and computes
cross-entropy; only `generate` takes the short path.
