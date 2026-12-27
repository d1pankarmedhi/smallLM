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
| 12 | Deep and thin at the same parameter count (43 layers, width 96) | | not measured yet | | | | |
| 13 | 8k BPE vocabulary trained on the corpus | | not measured yet | | | | |
| 14 | Latent KV cache, 4x smaller per-token cache (MLA) | | not measured yet | | | | |
| 15 | Combined modern stack: tying, RMSNorm, SDPA, SwiGLU, RoPE, GQA | | not measured yet | | | | |
| 16 | Scaled residual init, shorter warmup, cosine vs WSD | | not measured yet | | | | |
| 17 | Weight decay groups, then Muon (--set optimizer=muon) | | not measured yet | | | | |
| 18 | Fused qkv, fused AdamW, activation checkpointing, opt-in compile | | not measured yet | | | | |
| 19 | Gradient accumulation: effective batch 64 on the same token budget | | not measured yet | | | | |
