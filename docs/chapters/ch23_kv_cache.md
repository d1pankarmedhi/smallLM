# Chapter 23: The KV cache

**Diagram:** [open the figure](../diagrams/ch23_kv_cache.html)

**Question:** Generation in chapters 04 to 19 is naive: for every new token the
whole window is run through the model again. Which part is repeated?

## First principles

Generation predicts one token at a time. The model takes ids (B, T), T at most
`context_size = 512`, and embeds them to (B, T, 128). Each of 8 blocks computes
a query, key and value per position, each (B, 8, T, 16) (8 heads of width 16).
Query i scores key j as `q_i . k_j / sqrt(16)`, masked so i sees only j <= i;
softmax turns scores into weights over the values. The output head maps hidden
states to 50257 logits per position, one score per token.

`generate_naive` reruns the window each step: feed the last 512 tokens, take
`logits[:, -1, :]`, sample, append, repeat. For the benchmark's 8-token prompt
and 100 new tokens (context 128), it runs windows of length 8..107, 5750 token
positions. The causal mask makes position i depend only on tokens 0..i, so
appending cannot change earlier keys and values.

## The idea

Cache past keys and values per layer. Prefill the prompt once, then run one
token per step, appending its k and v to the cache so attention reads the
stored history. Per-token cost stops growing with context, and projected
positions grow linearly with output length. This is the attention cache of the
original transformer decoder (Vaswani et al. 2017).

## Step by step

1. Prefill: prompt (B, L), with B = 1, L = 8 in the benchmark.
   `forward_with_cache(idx, None, start_pos=0)` uses positions `arange(0, L)`,
   builds q, k, v of shape (B, 8, L, 16) per block, masks with `tril[:L, :L]`,
   and returns `new_cache = (k, v)`. Logits are (B, L, 50257); `cache_pos = L`.
2. Decode: while `cache_pos < 512`, call `forward_with_cache(idx_next, cache,
   start_pos=cache_pos)` with `idx_next` of shape (B, 1). Position embedding
   uses `cache_pos`, not 0. New k and v of shape (B, 8, 1, 16) append along dim
   2, giving (B, 8, cache_pos + 1, 16); 100 new tokens is 107 positions
   against 5750.
3. Mask: S = cache_pos + 1 keys, T = 1 query. Take the last T rows of the
   S x S lower triangle, `tril[:S, :S][-T:, :]`; for T = 1 it sees all keys
   0..S-1. Scores `q @ k^T` are (B, 8, 1, S), scaled by `1 / sqrt(16)`.
4. At `cache_pos == context_size`, re-prefill the last 512 tokens with
   `start_pos = 0` and reset `cache_pos`.

```text
logits, cache = model.forward_with_cache(prompt, None, start_pos=0)
pos = prompt.shape[1]
for step in range(max_new_tokens - 1):
    next_id = sample(logits[:, -1, :])
    tokens = cat([tokens, next_id], dim=1)
    if pos >= context_size:
        window = tokens[:, -context_size:]
        logits, cache = model.forward_with_cache(window, None, start_pos=0)
        pos = window.shape[1]
    else:
        logits, cache = model.forward_with_cache(next_id, cache, start_pos=pos)
        pos += 1
```

## What changed in the code

`smalllm/chapters/ch23_kv_cache/model.py`, same modules and parameter names as
chapter 04. `CausalSelfAttention.forward` (lines 49-73) accepts `kv_cache`,
concatenates past k and v (lines 57-58), returns `new_cache` (line 59), and
builds the mask (line 66). `forward_with_cache` (lines 140-163) sets positions
from `start_pos` (line 153); `generate` (lines 165-208) prefills at line 182,
decodes at lines 203-205, and rolls the window at lines 195-201. Training
passes `kv_cache=None` (line 132).

## Result

Identical to chapter 04 by design (same model, different generation path), so
there is no chapter JSON: this row is not measured yet. The gain is faster
generation, measured by the generation path (`scripts/bench_generation.py`,
`results/inference_bench.json`), not by BPB. The chapter 04 row, from
`results/ch04_transformer.json`:

| Field | Value |
|---|---|
| Params | 14564945 |
| Val BPB (3 seeds) | 0.8665 +- 0.0008 |
| Uniform BPB | 3.837 |
| Wall time (s) | 556.0 |
| Device | Tesla T4 |

On CPU with the small config (`vocab_size = 50257`, `context_size = 128`,
`n_embd = 64`, `n_head = 4`, `n_layer = 2`), random seed-1337 weights, an
8-token prompt, greedy decoding and 100 new tokens, the naive path takes
8.0851 ms/token (123.68 tokens/s). The cached path takes 4.4249 ms/token
(225.99 tokens/s), about 1.8x faster, with matching greedy tokens.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch23_kv_cache
```

## What to notice

The cache stores activations, not parameters, so parameter count stays 14564945
and training is unchanged; the table is chapter 04's.

Decode passes `start_pos=cache_pos` so position embedding uses the absolute
place; passing 0 would reset later tokens to the start. For T = 1 the mask
allows all S keys; a T-by-T mask has the wrong shape and hides history.

Even with 53.7x fewer token positions (107 against 5750), speedup is 1.8x: on
CPU, batch 1, two layers and width 64, Python overhead and small matmuls
dominate. At `cache_pos == context_size`, the window roll re-prefills 512
tokens.

## Check yourself

1. Why can a cached decode step run on one token?
2. A 20-token prompt generates 10 tokens, context 512. How many positions do
   the naive and cached paths process?
3. For T = 1 and S = 300 cached keys, what is the score shape and which mask
   rows are used?

**Answers.**

1. Earlier hidden states and their keys and values depend only on tokens up
   to their position; the new token cannot change them, so only its q, k and v
   are new.
2. Naive windows have lengths 20..29, summing to 245 positions; cached runs
   one prefill of 20 plus 9 decodes, 29.
3. Scores are (8, 1, 300); the mask is the last row of the 300 x 300 lower
   triangle, all True, so query 299 sees keys 0..299.
