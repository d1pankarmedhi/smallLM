# Measured results

| Ch | What changes | Params | Val BPB | Seeds | Train tok/s | Wall time | Device |
|---|---|---|---|---|---|---|---|
| 00 | The instrument: tokenizer, split, bits per byte, uniform and unigram baselines | - | 2.0799 | 1 | - | - | cpu |
| 01 | Counting bigram table with backoff, no gradients | 268,268 | 1.3245 | 1 | - | 7s | cpu |
| 02 | Fixed-window MLP language model (Bengio 2003) | | not measured yet | | | | |
| 03 | Single-head causal attention | | not measured yet | | | | |
| 04 | Transformer baseline: multi-head, residual, LayerNorm, 8 blocks | 14,564,945 | 0.8665 +- 0.0008 | 3 | 35,963 | 556s | Tesla T4 |
| 05 | Weight tying between embedding and output head | 8,081,792 | 0.8571 | 1 | 37,460 | 534s | Tesla T4 |
| 06 | RMSNorm instead of LayerNorm | 14,562,769 | 0.8681 | 1 | 35,022 | 571s | Tesla T4 |
| 07 | Fused scaled dot-product attention | 14,564,945 | 0.8652 | 1 | 63,325 | 316s | Tesla T4 |
| 08 | SwiGLU gated MLP, parameter matched | 14,568,017 | 0.8379 | 1 | 35,567 | 562s | Tesla T4 |
| 09 | Rotary position embeddings (RoPE) | 14,499,409 | 0.7999 | 1 | 35,285 | 567s | Tesla T4 |
| 10 | ALiBi: distance penalty instead of position embeddings | 14,499,409 | 0.8837 | 1 | 30,829 | 649s | Tesla T4 |
| 11 | Grouped-query attention: 2 KV heads for 8 query heads | 14,368,337 | 0.8826 | 1 | 36,106 | 554s | Tesla T4 |
| 12 | Deep and thin at the same parameter count (43 layers, width 96) | 14,545,681 | 0.8112 | 1 | 9,822 | 2036s | Tesla T4 |
| 13 | 8k BPE vocabulary trained on the corpus | 3,754,240 | 0.8636 | 1 | 55,136 | 363s | Tesla T4 |
| 14 | Latent KV cache, 4x smaller per-token cache (MLA) | 14,499,409 | 0.9136 | 1 | 35,904 | 557s | Tesla T4 |
| 15 | Combined modern stack: tying, RMSNorm, SDPA, SwiGLU, RoPE, GQA | 7,820,544 | 0.7926 | 1 | 60,997 | 328s | Tesla T4 |
| 16 | Scaled residual init, shorter warmup, cosine vs WSD | 14,564,945 | 0.8465 | 1 | 35,822 | 558s | Tesla T4 |
| 17 | Weight decay groups: no decay on 1D params | 14,564,945 | 0.8621 | 1 | 35,807 | 558s | Tesla T4 |
| 17b | Muon optimizer for hidden matrices (AdamW for embedding/head) | 14,564,945 | 0.7679 | 1 | 30,618 | 653s | Tesla T4 |
| 18 | Fused qkv, fused AdamW, activation checkpointing, opt-in compile | 14,564,945 | 0.8659 | 1 | 36,726 | 544s | Tesla T4 |
| 19 | Gradient accumulation: effective batch 64 on the same token budget | 14,564,945 | 1.0596 | 1 | 36,737 | 544s | Tesla T4 |
| 20 | Input pipeline: materialized windows vs on-the-fly Batcher, DataLoader workers | - | see chapter page | 1 | - | - | cpu |
| 21 | Data size and duplication: 10/25/50/100% and 2x/4x copies with counting models | - | see chapter page | 1 | - | - | cpu |
| 22 | Dropout and weight decay sweep via config overrides | | not measured yet | | | | |
| 23 | KV cache: prefill once, decode one token at a time | | not measured yet | | | | |
| 24 | Static preallocated cache, no per-step torch.cat | | not measured yet | | | | |
| 25 | Output head on the last position only | | not measured yet | | | | |
| 26 | Decoding controls: temperature, top-k, top-p, repetition penalty, EOS stop | | not measured yet | | | | |
| 27 | Prompt-lookup speculative decoding, lossless under greedy | | not measured yet | | | | |
| 28 | Weight-only int8 and int4 quantization, measured on BPB | | not measured yet | | | | |
| 29 | Batched generation with per-row EOS stopping | | not measured yet | | | | |
