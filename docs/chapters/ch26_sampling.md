# Chapter 26: Decoding strategies

**Diagram:** [open the figure](../diagrams/ch26_sampling.html)

## First principles

After a forward pass the model gives one logit vector per row, of shape
`(B, 50257)`. A logit is a raw score; softmax turns a row into probabilities
by exponentiating each score and dividing by the sum. The model has 14,564,945
parameters and predicts one token at a time from a window of up to 512 tokens.

Turning probabilities into a token is a separate choice. Greedy decoding
always takes the top score: deterministic, but prone to repetition. Sampling
from all 50257 entries can pick from the long tail. Temperature divides logits before softmax: for `[2.0, 1.0, 0.0]` the
probabilities go from `[0.6652, 0.2447, 0.0900]` at 1.0 to
`[0.8668, 0.1173, 0.0159]` at 0.5 and `[0.5065, 0.3072, 0.1863]` at 2.0.
Top-k keeps only the k highest scores. Top-p, or nucleus sampling, keeps the
smallest set whose cumulative probability reaches p. A repetition penalty
pushes down ids already in the row, and an end id stops the loop. This is the
truncation recipe described with nucleus sampling by Holtzman et al. (2020).

## The idea

The transformer stays chapter 04's. The model owns `generate`, so the decoding
loop and its knobs live in the chapter, not the harness. Each step runs
the full window, takes the last logits, optionally applies the repetition
penalty, then either takes an argmax or samples through `filter_logits` from
`smalllm.core.sampling`. No weight changes.

## Step by step

1. Run the window through the model and take `logits[:, -1, :]`, shape
   `(B, 50257)`.
2. If `repetition_penalty != 1.0`, for the unique ids in each row divide
   positive logits and multiply negative logits by the penalty; 1.0 disables
   it.
3. If `temperature == 0.0`, take `argmax`; top-k and top-p are skipped.
4. Otherwise `filter_logits` divides by `max(temperature, 1e-6)`, masks
   everything below the k-th largest when top-k is set, drops tokens whose
   preceding cumulative probability exceeds top-p, and returns a softmax.
5. `torch.multinomial` draws one token per row, which is appended. Stop if
   `eos_id` is set and every row sampled that id in this step.

```
logits = model(window)[:, -1, :]        # (B, 50257)
apply repetition penalty to ids seen in each row
if temperature == 0.0:
    next = argmax(logits)
else:
    probs = filter_logits(logits, temperature, top_k, top_p)
    next = torch.multinomial(probs, 1)
append next; stop if all rows sampled eos_id
```

## What changed in the code

In `smalllm/chapters/ch26_sampling/model.py`, `generate` (lines 145-179) is
new; the transformer classes and `forward` are unchanged. The repetition
penalty is inline at lines 162-168, the greedy branch at lines 170-171, and
temperature, top-k and top-p filtering is delegated to `filter_logits` in
`smalllm/core/sampling.py`. Defaults: temperature 1.0, no top-k, no top-p, no
end id, penalty 1.0. The config (lines 40-46) is chapter 04's:
vocab_size 50257, context_size 512, n_embd 128, n_head 8, n_layer 8.

## Result

Identical to chapter 04 by design (same model, different generation path), so
there is no chapter JSON: this row is not measured yet. Decoding behaviour per
setting is read off the fixed-seed samples, not off BPB. The chapter 04 row,
from `results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

This chapter has no training row of its own; the weights and loss are chapter
04's. BPB comes from full logits before any decoding policy runs, so it cannot
change. `results/inference_bench.json` has no row here either; read the
fixed-seed samples.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch26_sampling
```

## What to notice

Temperature is applied first, then top-k, then top-p, then softmax. Low
temperature sharpens the distribution so the nucleus is small; high
temperature flattens it so the same p keeps more tokens.

At temperature 0.0 `generate` returns `argmax` directly, so top-k and top-p
have no effect there. The repetition penalty runs before that branch, so it
does change greedy output. For negative logits, multiplying by a penalty above
1 makes a seen token less likely; dividing would move it toward zero.

The end check asks whether every row sampled `eos_id` in the same step. For a
single row that is ordinary stopping; for a batch it does not track rows
finished earlier, which chapter 29 adds. The loop re-runs the full window
every step, without a KV cache.

## Paper

Holtzman et al. (2020), "The Curious Case of Neural Text Degeneration",
https://arxiv.org/abs/1904.09751, introduced nucleus (top-p) sampling, which
keeps the smallest token set whose cumulative probability reaches p and
truncates the unreliable tail. The paper reports that maximization-based
decoding degenerates into repetition while pure sampling drifts into
incoherent text; the paper illustrates both failure modes with GPT-2 Large.
Fan, Lewis and Dauphin (2018), "Hierarchical Neural Story Generation",
https://arxiv.org/abs/1805.04833, uses top-k sampling from the k = 10 most
likely candidates, the truncation rule used for the top-k knob here. Keskar et
al. (2019), "CTRL: A Conditional Transformer Language Model for Controllable
Generation", https://arxiv.org/abs/1909.05858, introduces penalized sampling
that discounts the scores of previously generated tokens, the repetition
penalty applied before decoding. Hinton, Vinyals and Dean (2015), "Distilling
the Knowledge in a Neural Network", https://arxiv.org/abs/1503.02531, raises
the softmax temperature to soften a teacher distribution, the same temperature
scaling used in `filter_logits`.

**Paper figure:** [open the figure](../diagrams/ch26_sampling_paper.html)

Drawn from the nucleus and top-k methods in Holtzman et al. (2020) and Fan et
al. (2018), the figure shows the order implemented by `generate` and
`filter_logits`: repetition penalty, temperature division, top-k and top-p
truncation with renormalization, then one multinomial draw. Its worked example starts from
sorted probabilities 0.50, 0.30, 0.15 and 0.05: top-p 0.90 keeps the first
three and renormalizes them by 0.95, while temperature 0.0 takes argmax before
the filtering.

