"""Chapter registry used by the results renderer and the docs.

Each entry: number, folder id, short "what changes" for the master table,
and the part it belongs to. Keep it in sync as chapters land.
"""

CHAPTERS = [
    {"num": "00", "id": "ch00_metric", "part": "0", "change": "The instrument: tokenizer, split, bits per byte, uniform and unigram baselines"},
    {"num": "01", "id": "ch01_bigram", "part": "0", "change": "Counting bigram table with backoff, no gradients"},
    {"num": "02", "id": "ch02_mlp", "part": "0", "change": "Fixed-window MLP language model (Bengio 2003)"},
    {"num": "03", "id": "ch03_attention", "part": "0", "change": "Single-head causal attention"},
    {"num": "04", "id": "ch04_transformer", "part": "0", "change": "Transformer baseline: multi-head, residual, LayerNorm, 8 blocks"},
    {"num": "05", "id": "ch05_tying", "part": "1", "change": "Weight tying between embedding and output head"},
    {"num": "06", "id": "ch06_norm", "part": "1", "change": "RMSNorm instead of LayerNorm"},
    {"num": "07", "id": "ch07_sdpa", "part": "1", "change": "Fused scaled dot-product attention"},
    {"num": "08", "id": "ch08_swiglu", "part": "1", "change": "SwiGLU gated MLP, parameter matched"},
    {"num": "09", "id": "ch09_rope", "part": "1", "change": "Rotary position embeddings (RoPE)"},
    {"num": "10", "id": "ch10_alibi", "part": "1", "change": "ALiBi: distance penalty instead of position embeddings"},
    {"num": "11", "id": "ch11_gqa", "part": "1", "change": "Grouped-query attention: 2 KV heads for 8 query heads"},
    {"num": "12", "id": "ch12_shape", "part": "1", "change": "Deep and thin at the same parameter count (43 layers, width 96)"},
    {"num": "13", "id": "ch13_vocab", "part": "1", "change": "8k BPE vocabulary trained on the corpus"},
    {"num": "14", "id": "ch14_mla", "part": "1", "change": "Latent KV cache, 4x smaller per-token cache (MLA)"},
    {"num": "15", "id": "ch15_modern", "part": "1", "change": "Combined modern stack: tying, RMSNorm, SDPA, SwiGLU, RoPE, GQA"},
    {"num": "16", "id": "ch16_schedule", "part": "2", "change": "Scaled residual init, shorter warmup, cosine vs WSD"},
    {"num": "17", "id": "ch17_optimizer", "part": "2", "change": "Weight decay groups: no decay on 1D params"},
    {"num": "17b", "id": "ch17_muon", "part": "2", "change": "Muon optimizer for hidden matrices (AdamW for embedding/head)"},
    {"num": "18", "id": "ch18_precision", "part": "2", "change": "Fused qkv, fused AdamW, activation checkpointing, opt-in compile"},
    {"num": "19", "id": "ch19_batch", "part": "2", "change": "Gradient accumulation: effective batch 64 on the same token budget"},
    {"num": "20", "id": "ch20_pipeline", "part": "2", "change": "Input pipeline: materialized windows vs on-the-fly Batcher, DataLoader workers"},
    {"num": "21", "id": "ch21_data", "part": "2", "change": "Data size and duplication: 10/25/50/100% and 2x/4x copies with counting models"},
    {"num": "22", "id": "ch22_regularization", "part": "2", "change": "Dropout and weight decay sweep via config overrides"},
    {"num": "23", "id": "ch23_kv_cache", "part": "3", "change": "KV cache: prefill once, decode one token at a time"},
    {"num": "24", "id": "ch24_static_cache", "part": "3", "change": "Static preallocated cache, no per-step torch.cat"},
    {"num": "25", "id": "ch25_last_logits", "part": "3", "change": "Output head on the last position only"},
    {"num": "26", "id": "ch26_sampling", "part": "3", "change": "Decoding controls: temperature, top-k, top-p, repetition penalty, EOS stop"},
    {"num": "27", "id": "ch27_speculative", "part": "3", "change": "Prompt-lookup speculative decoding, lossless under greedy"},
    {"num": "28", "id": "ch28_quantization", "part": "3", "change": "Weight-only int8 and int4 quantization, measured on BPB"},
    {"num": "29", "id": "ch29_batching", "part": "3", "change": "Batched generation with per-row EOS stopping"},
]
