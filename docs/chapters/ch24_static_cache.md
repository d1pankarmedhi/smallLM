# Chapter 24: A static preallocated cache

**Diagram:** [open the figure](../diagrams/ch24_static_cache.html)

## First principles

Chapter 23's cache holds keys and values shaped (B, n_head, S, head_dim), with
`head_dim = 16` and S positions so far. With the default config (B = 1,
n_head = 8, context_size = 512), one k cache at full length is
1 * 8 * 512 * 16 = 65536 values; k and v across 8 layers in float32 are
65536 * 2 * 8 * 4 = 4194304 bytes, about 4 MB.

At length S, `torch.cat([past_k, k], dim=2)` allocates a new
(B, n_head, S, head_dim) tensor, copies all S past entries plus the new one,
and discards the old one. Over 512 tokens that is 512 copies per layer, with
lengths summing to roughly 1 + 2 + ... + 512 = 131328 positions times k and
v. The shape changes every step, so a CUDA graph, a recorded fixed kernel
sequence, cannot capture it.

## The idea

Preallocate one fixed k and v buffer per layer, sized to `context_size`,
writing new keys and values in place. Attention reads the whole buffer,
treats the first `length` slots as valid, and masks the rest to -inf before
softmax. The buffer never reallocates, every decode step has the
same shapes, and `@torch.inference_mode()` replaces `torch.no_grad()`.

## Step by step

1. `generate` allocates per block `k_buf` and `v_buf` shaped (B, n_head,
   context_size, head_dim); default (1, 8, 512, 16), benchmark (1, 4, 128, 16).
2. Prefill: `idx_cond = idx[:, -ctx:]`, then `self(idx_cond, caches=caches,
   pos=0)`. For an 8-token prompt, q, k, v are (B, 8, 8, 16), slice-written to
   slots 0..7. Scores `q @ k_buf^T` are (B, 8, 8, 512); the mask keeps
   `tril[0:8, 0:8]` and sets the rest to -inf. Sample the first token;
   `cache_pos = 8`.
3. Decode: while `cache_pos < context_size`, call `self(idx_next,
   caches=caches, pos=cache_pos)` with T = 1; slice writes store k and v at
   slot `cache_pos`. `attention_from_cache` gets `length = cache_pos + 1`;
   scores are (B, H, 1, context_size), the valid row is
   `tril[length - 1 : length, :length]`, and the rest is -inf.
4. At `cache_pos == context_size`, re-prefill `idx[:, -context_size:]` with
   `pos = 0`; writes overwrite from slot 0. `@torch.inference_mode()` and
   `self.eval()` turn off autograd and dropout; training uses `forward` without
   a cache.

```text
caches = [(zeros(B, H, ctx, D), zeros(B, H, ctx, D)) for layer in layers]
logits, _ = model(prompt, caches=caches, pos=0)     # writes slots 0..L-1
pos = prompt.shape[1]
# per decode step:
k_buf[:, :, pos : pos + T, :] = k                  # in place
length = pos + T
wei = q @ k_buf^T * head_dim**-0.5
valid = tril[length - T : length, :length] inside first `length` columns
wei = wei.masked_fill(~valid, -inf)
out = softmax(wei) @ v_buf
```

## What changed in the code

`smalllm/chapters/ch24_static_cache/model.py`, same weights and parameter names
as chapter 23. `attention_from_cache` (lines 67-81) scores against the full
buffer (line 73), builds the valid mask (line 78), fills invalid slots with
-inf (line 79), and applies v_buf (line 81). `CausalSelfAttention.forward`
(lines 83-102) keeps no-cache attention (89-93), writes in place (97-98), and
calls `attention_from_cache` (99). `LanguageModel.forward` (lines 153-169)
accepts `caches` and `pos`; `generate` (lines 171-228) allocates buffers
(190-198), prefills (201-202), decodes or rolls (210-220), under
`@torch.inference_mode()` (171).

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

On the same CPU run as chapter 23 (`vocab_size = 50257`, `context_size = 128`,
`n_embd = 64`, `n_head = 4`, `n_layer = 2`, random weights, greedy, 100 new
tokens), chapter 23's growing cache takes 4.4249 ms/token (225.99 tokens/s)
and the fixed-buffer path takes 4.3152 ms/token (231.74 tokens/s), about 2.5%
faster. Both beat chapter 04's naive 8.0851 ms/token (123.68 tokens/s), and
both match its greedy tokens.

## Run it

```sh
colab exec -s smalllm -- python /content/smalllm/scripts/run_chapters.py --chapters ch24_static_cache
```

## What to notice

The static cache does not reduce attention arithmetic: `attention_from_cache`
multiplies q against the full `context_size` buffer, scoring masked slots. The
win is removing per-step `torch.cat` allocation and copy and keeping shapes
fixed; at 128 slots, 4.4249 -> 4.3152 ms/token.

The mask is the correctness condition: slots 0..length-1 use the last T rows
of the lower triangle, later slots are -inf, so their weight is zero and v
entries add nothing. Without it, unused zero slots shift every output.

The buffer is `context_size` slots regardless of generated tokens: the
benchmark uses 107 of 128. The docstring notes fixed shapes are what CUDA graph
capture needs later; this chapter captures none.

## Paper

Kwon et al. (2023), "Efficient Memory Management for Large Language Model
Serving with PagedAttention", https://arxiv.org/abs/2309.06180, shows that KV
cache memory in serving systems grows and shrinks dynamically and is wasted by
fragmentation and redundant duplication. The paper introduces PagedAttention,
which stores KV cache in fixed-size blocks allocated on demand like virtual
memory pages, and reports that vLLM improves throughput 2-4x over
FasterTransformer and Orca at the same latency. That work manages many requests
across a shared memory pool; this chapter applies the fixed-shape idea to one
sequence.

The Hugging Face Transformers documentation, "Cache strategies",
https://huggingface.co/docs/transformers/main/en/kv_cache, describes
`StaticCache` as a fixed-size cache that pre-allocates a maximum length for the
key-value pairs and supports `torch.compile`, with higher expected memory use
than the default `DynamicCache`.

**Paper figure:** [open the figure](../diagrams/ch24_static_cache_paper.html)

The figure contrasts chapter 23's per-step `torch.cat` reallocation, which at
full length copies 1 + 2 + ... + 512 = 131,328 positions per layer for k and
for v, with one preallocated (B, 8, 512, 16) buffer per layer written at
`cache_pos` and masked past S; at default shapes that buffer is 4,194,304 bytes
for k and v across 8 layers in float32. On the shared CPU benchmark the static path moves from
4.4249 to 4.3152 ms/token (225.99 to 231.74 tokens/s), matching
`attention_from_cache` and `generate` in
`smalllm/chapters/ch24_static_cache/model.py`.
