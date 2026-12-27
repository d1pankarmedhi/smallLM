# Measured results

| Ch | What changes | Params | Val BPB | Seeds | Train tok/s | Wall time | Device |
|---|---|---|---|---|---|---|---|
| 00 | The instrument: tokenizer, split, bits per byte, uniform and unigram baselines | - | 2.0799 | 1 | - | - | cpu |
| 01 | Counting bigram table with backoff, no gradients | 268,268 | 1.3245 | 1 | - | 7s | cpu |
| 02 | Fixed-window MLP language model (Bengio 2003) | | not measured yet | | | | |
| 03 | Single-head causal attention | | not measured yet | | | | |
| 04 | Transformer baseline: multi-head, residual, LayerNorm, 8 blocks | 14,564,945 | 0.8665 +- 0.0008 | 3 | 35,963 | 556s | Tesla T4 |
| 05 | Weight tying between embedding and output head | | not measured yet | | | | |
| 06 | RMSNorm instead of LayerNorm | | not measured yet | | | | |
| 07 | Fused scaled dot-product attention | | not measured yet | | | | |
| 08 | SwiGLU gated MLP, parameter matched | | not measured yet | | | | |
| 09 | Rotary position embeddings (RoPE) | | not measured yet | | | | |
| 10 | ALiBi: distance penalty instead of position embeddings | | not measured yet | | | | |
| 11 | Grouped-query attention: 2 KV heads for 8 query heads | | not measured yet | | | | |
| 12 | Deep and thin at the same parameter count (43 layers, width 96) | | not measured yet | | | | |
