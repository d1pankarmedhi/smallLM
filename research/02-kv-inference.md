# Research brief 02 — Inference and KV-cache optimizations for a ~14.6M GPT-2-style model

**Scope:** `E:/dev/AI/smallLM`, from-scratch PyTorch GPT-2 clone. `context_size=512`, `n_embd=128`, `n_head=8` (head_dim 16), `n_layer=8`, `vocab=50257`, ~14.56M params. Generation loop in `smalllm/model/lm.py`; correctness harness `benchmark_kv_cache.py` (fixed seed, `torch.equal` on sampled tokens). Target hardware: GTX 1650 4GB (sm75, ~128 GB/s, 1 MB L2) or CPU.

Legend for **Support**: *direct* = the source states it; *interpretation* = my reading of source data; *inference* = my own calculation for this repo, not from a source.

---

## TL;DR

This model is **overhead-bound and weight-traffic-bound, not KV-cache-bound**. Before copying any serving-stack technique from 7B–70B papers, look at the arithmetic (§1): the KV cache is ~4 MiB in fp32 and ~12% of the bytes moved per decoded token, while the `lm_head` alone (6.48M params, 44% of the model) is ~70% of the bytes. That single fact reorders almost the whole list:

- **Do now:** `torch.inference_mode`, static preallocated KV buffers (no `torch.cat`), `torch.compile(mode="reduce-overhead")` on the decode step, and computing `lm_head` only on the last position. These attack CPU launch overhead and wasted `lm_head` FLOPs — the actual bottlenecks.
- **Do later / as teaching material:** batched generation with per-sequence positions, prompt-lookup (n-gram) speculative decoding, torchao int8 weight-only (with a hardware caveat on sm75), sampling controls + EOS stop.
- **Skip (be honest in the write-up):** KV quantization, H2O/SnapKV/StreamingLLM eviction, paged attention block tables, chunked prefill, MLA/CLA/YOCO, prefix caching, learned speculative drafters. At 512 context / batch 1 / 14M params these either save ≤5% of traffic, are net-negative on throughput, or break the `torch.equal` contract by design.

| # | Technique | Expected win at this scale | Effort | Token-equality risk | Verdict |
|---|---|---|---|---|---|
| 1 | Static preallocated KV cache (mask, no `cat`) | 5–15% per-step; prerequisite for #2 | S | Low (masking, see §2) | **Implement now** |
| 2 | `torch.compile` decode step (`reduce-overhead`) + `inference_mode` | ~2–3× (overhead-bound regime) | M | Medium (kernels change numerics) | **Implement now** |
| 3 | `lm_head` on last position only | Removes ~80% of prefill/naive-path FLOPs | S | Low (ULP only) | **Implement now** (not on original list) |
| 4 | Sampling controls + EOS stop | Real wall-time cut in interactive use; no decode speedup | S | None if applied to both paths | **Implement now** (EOS), later (top-k/p) |
| 5 | Batched generation, per-sequence positions | Near-linear throughput up to memory limit; 0 latency gain | M–L | N/A (RNG stream per row) | **Later** |
| 6 | Weight-only int8 (torchao) | ~1.3–1.5× if dequant fuses; likely ~1× on GTX 1650 (sm75) | S | High (different weights) | **Later** (test on CPU first) |
| 7 | Prompt-lookup / n-gram speculative decoding | 1.25–1.5× at 1–2B; uncertain at 14M, likely ≤1.2× | M | High (lossless sampling needs exact RNG) | **Later** (educational) |
| 8 | int8/int4 KV quantization | ≤5% traffic saved, likely net 0 | M | High | **Skip** |
| 9 | H2O / SnapKV / StreamingLLM eviction | Negative (adds overhead, no capacity pressure) | M–L | Breaks by design | **Skip** |
| 10 | Paged attention / block tables | ~0 (no fragmentation at B=1, S=512) | L | Low | **Skip** (teach only) |
| 11 | Chunked prefill | Negative at 512 prompt | M | None | **Skip** |
| 12 | MLA / CLA / YOCO shared cache | Saves 2–4 MiB; needs retraining | L | N/A | **Skip** (architecture talk only) |
| 13 | Prefix/prompt caching across calls | 1 prefill per shared prefix; ≤~1 decode step here | S–M | Low | **Skip / later** |
| 14 | Learned speculative drafters (EAGLE/Medusa/Kangaroo) | <1× likely; drafting overhead dominates | L | High | **Skip** |

---

## 1. The arithmetic that decides everything (all *inference*, computed from the repo source)

Parameter split (`lm.py`, `transformer.py`, `attention.py`, `mlp.py`; MLP is 128→512→128):

| Component | Params | Share | Bytes read per decode token (fp32, B=1) |
|---|---|---|---|
| `token_embedding_table` | 6.43M | 44.2% | ~0 (one row looked up) |
| `lm_head` (50257×128 + bias) | 6.48M | 44.5% | **25.9 MB** |
| 8 × transformer block (attn 65,664 + MLP 131,712 + LN) | 1.58M | 10.9% | 6.3 MB |
| `position_embedding_table`, `ln_f` | 0.07M | 0.4% | ~0 |
| **Total** | **14.56M** | 100% | **~32.2 MB weights + KV** |

KV cache at `B=1, S=512, n_layer=8, n_embd=128` (`2 × L × S × n_embd × bytes`):

- fp32: **4.19 MB** (8 KiB/token) → **11.5%** of the ~36.4 MB moved per decode step
- fp16/bf16: 2.10 MB → 6%
- int8: 1.05 MB → 3%; int4: 0.52 MB → 1.5%

Consequences (inference):

1. **Quantizing the KV cache can save at most ~5–6% of per-token memory traffic** at 512 context, before subtracting the per-step quantize/dequantize kernels you add. There is no capacity problem: 4 MB fits comfortably even in a 1 MB L2 plus HBM spill, and the model + cache together are ~62 MB against 4 GB. Every KV-compression paper cited below motivates itself with cache *capacity* and *long-context attention* at 7B–70B; neither bottleneck exists here.
2. **`lm_head` dominates.** Three of the four things worth doing are about `lm_head` or launch overhead, not attention. (The 6.43M-param embedding is *not* tied to `lm_head` in this codebase, so it is unused weight at inference except for the one lookup; it is not a speed problem, only unused memory.)
3. **The naive baseline is ~5× slower than it needs to be for the wrong reason.** In `lm.py`, `forward()` computes `logits` for all `T` positions and `generate()` then takes `logits[:, -1, :]`. In the naive path at `T=512` that is 512 × 6.48M ≈ 3.3 G MACs per token of discarded work, versus ~0.8 G for the whole transformer body. Same waste in the cached path's prefill. This is the single cheapest fix in the repo and it is not usually on anyone's KV-cache list.
4. **Decode is launch-bound.** At ~36 MB per token and roughly 60–70% achievable bandwidth on a 1650 (~85 GB/s), pure bandwidth cost is ~0.4 ms/token; eager PyTorch will spend several times that launching ~150+ tiny kernels and doing Python bookkeeping for an 8-layer, 128-wide model. On CPU the story is the same at ~1.5–2.5 ms/token, mostly memory reads and dispatch. This is exactly the regime the PyTorch "GPT, Fast" post describes as "overhead bound" (*direct*: "We are now in the overhead-bound regime").

**Test gap worth noting:** with the default benchmark (`--prompt "Once upon a time"`, `--max_new_tokens 200`), total sequence length is ~204 < 512, so **the window-roll re-prefill branch in the cached path is never exercised** by the equality check. Any cache work should add a case with `max_new_tokens > 512` to cover it (*inference* from `benchmark_kv_cache.py` defaults).

---

## 2. Static preallocated KV cache instead of per-step `torch.cat`

**What it is.** Allocate `(B, n_head, context_size, head_dim)` buffers once per layer, write new K/V in-place at `pos`, and mask out the unused suffix in attention (`-inf` for positions ≥ current length) instead of copying the growing cache every step.

**Evidence.**
- PyTorch, *Accelerating Generative AI with PyTorch II: GPT, Fast* (2024, updated 2024-11-14): lists the two obstacles to fast batched compile as (a) cache reallocation/copy on every growth step and (b) the dynamic shapes that block CUDA graphs; static cache + masking resolves both. `mode="reduce-overhead"` + static cache moved their baseline from 25.5 to 107.0 tok/s (LLaMA-7B, A100, batch 1) — *direct*. https://pytorch.org/blog/accelerating-generative-ai-2/
- `gpt-fast` reference implementation of the static cache: https://github.com/meta-pytorch/gpt-fast/blob/main/generate.py
- Independent GPT-2 124M measurement on consumer hardware (RTX 2070): eager-with-`StaticCache` was *slower* than eager-with-`DynamicCache` (7.26 ms vs 6.73 ms/token), but static cache was required to run CUDA graphs, which reached 2.82 ms. So: static cache is an enabler, not a speedup by itself — *direct*, third-party repo, medium confidence. https://github.com/JohnScheuer/cuda-graph-decode-profiler

**Expected win at this scale.** The copy itself is cheap here (≤4 MB, ~0.05 ms at 85 GB/s) — the win is removing allocator churn and, mainly, unlocking `torch.compile`/CUDA graphs. Estimate 5–15% alone, much more combined with §3 (*inference*).

**Effort.** S: ~40 lines in `CausalSelfAttention.forward` (accept `pos`/`cache_len`, write into buffer, build mask from `S` and valid length) plus `Model.generate`.

**Risk to the equality check.** Low but real. Attention over a length-512 tensor with `-inf` padding is mathematically identical to attention over the true length, but the softmax reduction length and the `q @ k.T` GEMM shape change, so last-ULP differences are possible; under `multinomial` sampling, one flipped ULP can flip a token. Keep the dynamic path for the benchmark or compare with a tolerant check and a greedy mode.

**Verdict: implement now.** It is also the best teaching artifact in the list: the code shows exactly why serving engines preallocate.

---

## 3. `torch.compile` and `torch.inference_mode` on the decode loop

**What it is.** Wrap the single-token decode step (not the whole `generate`) in `torch.compile(..., mode="reduce-overhead", fullgraph=True)`; use `@torch.inference_mode()` instead of `@torch.no_grad()`.

**Evidence.**
- PyTorch (2024): decode is "heavily CPU overhead bound"; compile with `mode="reduce-overhead"` folds launch overhead and uses CUDA Graphs automatically, and also generates faster memory-bound kernels than cuBLAS for batch-1 mat-vecs. Reported >4× from compile + static cache on A100 (LLaMA-7B). https://pytorch.org/blog/accelerating-generative-ai-2/
- GPT-2 124M, RTX 2070, PyTorch 2.13 (third party, 2026): eager dynamic 6.73 ms/token → `torch.compile` 2.00 ms/token (3.31×); CUDA Graph alone 2.82 ms. GPT-2 355M: 12.46 → 4.75 ms. Finding: compile beats CUDA-graph-only at this model class, and compile helps *more* at smaller sizes because launch overhead is a larger share. https://github.com/JohnScheuer/cuda-graph-decode-profiler
- `inference_mode` vs `no_grad`: removes autograd/view-version bookkeeping (the `no_grad` path still tracks version counters on tensors used in views). Docs: https://docs.pytorch.org/docs/stable/notes/autograd.html#inference-mode. I found no credible head-to-head measurement of the delta for a 14M model; treat as a free few percent, not a headline (*inference*).

**Expected win at this scale.** The 2070 result is for a 124M model that is *less* overhead-bound than a 14M one, so ≥2× is a reasonable planning number for the cached path on GPU, with the decode step compiled and static shapes throughout — *interpretation*. Expect much less on CPU (Inductor's C++ path reduces dispatch but CPU time is already dominated by the memory reads; compile time is tens of seconds for a toy model).

**Effort.** M. The work is not `torch.compile` itself but the constraints it imposes: static shapes (needs §2), separate compile of prefill (variable prompt length) vs decode (fixed 1), no graph breaks from the Python `list` of per-layer caches, no data-dependent control flow in the step. Start by compiling only the decode step.

**Risk to the equality check.** Medium-high, and worth stating plainly in the repo: compiled Triton/Inductor kernels fuse and reorder reductions, so logits can differ from eager in the last ULPs. The honest contract is "identical tokens under greedy decoding in practice, not bitwise guaranteed under sampling." Compare compiled vs eager-with-cache with a temperature-0 path, or record a tolerance.

**Verdict: implement now**, behind a flag (`--compile`), and document the numeric caveat. This is the largest realistic speedup available in this repo.

---

## 4. Compute `lm_head` on the last position only

**What it is.** In `forward`, do `x = x[:, -1:, :]` before `ln_f`/`lm_head` whenever only the next-token logits are needed (always, in `generate`). Keep the full-logits path for training.

**Evidence.** None needed beyond the parameter counts in §1: `lm_head` is 6.48M params applied per token position; at `T=512` that is ~3.3 G MACs of discarded output per step, ~80% of prefill FLOPs and ~80% of the naive path's per-token FLOPs (*inference*). The constant factor is large enough that every practical engine does this.

**Expected win at this scale.** Cached path: prefill gets dramatically cheaper (its biggest cost is `lm_head` over `T` positions), so time-to-first-token drops a lot. Naive baseline: ~3–5× faster at long `T`, which *reduces the measured speedup of the KV cache* — the benchmark number will go down, and that is the correct, more honest number. Call this out in the write-up so nobody thinks the cache regressed.

**Effort.** S: 3 lines, gated by a `logits_last_only`/`targets is None` condition.

**Risk.** Low. Mathematically identical; GEMM shape `(1,1,128)` vs `(1,T,128)` may produce ULP differences, same caveat as above. Also keep the `(B,T,V)` return shape contract when `targets is not None`.

**Verdict: implement now.** Best value-per-line in this brief.

---

## 5. Batched generation with per-sequence position tracking

**What it is.** Run `B>1` rows through the decode step with a per-row `cache_pos` vector and a per-row causal mask; K/V cache shape stays `(B, n_head, S, head_dim)`.

**Evidence.** The memory-bandwidth argument is standard and directly measured at this model class: at batch 1 decode is memory-bound with every matmul a mat-vec (*direct*, PyTorch 2024 blog), so additional rows are nearly free until compute overtakes bandwidth. The same blog's tensor-parallelism section and gpt-fast's benchmarks show bandwidth-bound scaling. For a 14M model, weights are 32 MB read once per step regardless of `B`; the KV read grows as `B × 4 MB`, so at `B=64` the KV (268 MB fp32) becomes comparable to weights and batch-1 efficiency semantics stop holding — the crossover is around `B ≈ 8–32` (*inference*: 32 MB weights vs 4 MB/seq KV ⇒ at `B=8` KV equals weights).

**Expected win.** Latency per token: none (slightly worse). Throughput: up to `B×` until the KV traffic and attention cost dominate; likely still ≥8× at `B=8` on GPU (*inference*). Fully 4 GB-safe: 64 rows × 4 MB = 256 MB.

**Effort.** M–L: `generate` loop, per-row stop masks, ragged prompts need padding + attention mask, and the cache-write becomes a scatter by position.

**Risk.** The `torch.equal` check is not defined for `B>1` with `multinomial` per row (the RNG draw order changes). Test with greedy/temperature 0 and per-row comparisons, and expect differing token sequences from the `B=1` run — that is a semantics change, not a bug.

**Verdict: later.** Correct and rewarding, but it is a throughput feature on a repo whose benchmark is batch 1; do it after §2–§4 and with a greedy path so the equality check stays meaningful.

---

## 6. KV cache quantization (int8/int4 keys and values)

**What it is.** Store K/V in int8 (or int4) with per-channel/per-token scales; dequantize inside attention; usually keeps keys at higher precision than values.

**Evidence.**
- KIVI (2024): 2-bit KV with per-channel key quantization and per-token value quantization, tuning-free; reports accuracy comparable to fp16 on 7B–70B. https://arxiv.org/abs/2402.02750
- KVQuant (NeurIPS 2024): sub-4-bit KV with offline calibration; shows the memory case for 10M-token contexts. https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf
- KVTuner (2025): layer-wise mixed precision, showing accuracy depends on which layers get quantized. https://arxiv.org/abs/2502.04420
- QuaRot (2024) ablation: "negligible (at most 0.21) perplexity degradation up to 3-bit KV cache" for Llama2-70B. https://arxiv.org/abs/2404.00456
- Serving-systems view (MLSys 2025, *Rethinking KV Cache Compression*): compression techniques that add per-step work (quantization with on-the-fly scale handling, multi-pass attention) measure lower throughput than the memory savings suggest in serving setups. https://proceedings.mlsys.org/paper_files/paper/2025/file/26289c647c6828e862e271ca3c490486-Paper-Conference.pdf

**Expected win at this scale: negative to negligible.** The evidence above is unanimous that int8 KV is accuracy-safe at 7B+; it is equally clear that the payoff is a function of cache bytes relative to weights and context length. Here: ≤5% of per-token traffic saved (§1), minus 2 extra kernels per layer per step for quantizing new K/V and their scales. On a 1–2 ms step, 16 extra kernel launches is plausibly *slower* than fp32 attention on 512 tokens. Also note the codebase stores the cache as a Python list of tuples per layer; per-step quantization attributes (scales) double the bookkeeping — bad for readability, which the repo values.

**Effort.** M.

**Risk to equality.** High — quantized attention changes logits by more than ULP, sampled tokens will diverge from the fp32 naive path. It could only be validated against itself.

**Verdict: skip.** Optional one-paragraph "why not" section: at 4 MB of fp32 cache, KV quantization is a memory-capacity answer to a problem we do not have.

---

## 7. KV eviction and compression (H2O, SnapKV, StreamingLLM attention sinks)

**What they are.** H2O: keep heavy-hitter tokens plus recent tokens per head using accumulated attention scores. SnapKV: prefill-time selection of important KV positions (clustered attention observations) then keep a compressible budget. StreamingLLM: keep the first few "attention sink" tokens plus a rolling recent window so an infinite stream can be processed without re-prefill.

**Evidence.**
- H2O (NeurIPS 2023, arXiv 2306.14048): "Our implementation of H2O with 20% heavy hitters … improves throughput … by up to 29×, 29× and 3× over DeepSpeed Zero-Inference, HF Accelerate and FlexGen"; latency down up to 1.9×. Its own motivation is *the KV cache size* limiting batch size on OPT-6.7B/30B. https://arxiv.org/abs/2306.14048
- StreamingLLM (ICLR 2024, arXiv 2309.17453): the attention-sink observation — a small number of initial tokens soak up most attention mass; keeping 4 sinks + recent window enables streaming over 4M tokens with up to 22.2× speedup. https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf
- SnapKV (NeurIPS 2024, arXiv 2404.14469): 3.6× generation speed, 8.2× memory efficiency at 16K tokens, up to 380K context on one A100, negligible NIAH drop. https://arxiv.org/abs/2404.14469
- MLSys 2025 (*Rethinking KV Cache Compression*): "GEAR and H2O consistently lower the prefill throughput, with the gap widening as the prompt length increases … H2O requires a multi-pass attention operation as a result of high memory access overhead." https://proceedings.mlsys.org/paper_files/paper/2025/file/26289c647c6828e862e271ca3c490486-Paper-Conference.pdf
- Small-model study (2026): KV compression in small LMs can fail at the generation level (repetition collapse) rather than showing up in aggregate scores — a warning that "accuracy is unchanged" claims do not transfer to small models. https://doi.org/10.1109/access.2026.3754122

**Expected win at this scale.** Negative. There is no cache-capacity constraint (4 MB), attention is ~12–20% of per-token FLOPs at `S=512` and not the bottleneck (bandwidth is, and eviction does not reduce weight traffic), and eviction adds a scoring pass and scores/indices state that must be maintained per layer per step. H2O's measured throughput loss in real serving systems is the relevant precedent.

**Effort.** M–L for something honest (H2O needs per-head accumulated-score bookkeeping and top-k every step; SnapKV is prefill-only and needs a real long prompt to mean anything).

**Risk to equality.** Fatal by design. Eviction drops K/V entries → logits change → tokens diverge from the naive full-window path. Note that the *current* window-roll is exactly equivalent to naive (it re-prefills the same sliding window), and StreamingLLM-style sinks would deliberately break that equivalence. Any eviction demo must be measured against its own quality, not via `benchmark_kv_cache.py`.

**Verdict: skip.** Best as a sidebar: "StreamingLLM's sink tokens explain why the 4-token prompt behaves like it does, and `model generate --max_new_tokens 700` exercises the roll."

---

## 8. Paged attention concepts (block tables) without vLLM

**What it is.** Split KV memory into fixed-size blocks, keep a per-sequence table mapping logical blocks to physical slots, and gather in attention.

**Evidence.** PagedAttention (SOSP 2023, arXiv 2309.06180) — its abstract's problem statement is entirely about serving *batch throughput*: "the key-value cache memory for each request is huge and grows and shrinks dynamically… wasted by fragmentation and redundant duplication, limiting the batch size." vLLM's own docs mark the original paper description as historical. https://arxiv.org/abs/2309.06180 and https://docs.vllm.ai/en/stable/design/paged_attention/

**Expected win at this scale.** ~0. At `B=1` with a fixed 512 buffer there is no fragmentation, no preemption, no variable-length sharing, and no duplication. In eager PyTorch, gathering blocks via a table adds a `torch.index_select` per layer per step and turns the clean `tril` mask into an index-based one — strictly slower and much less readable.

**Effort.** M (and a readability tax the repo cannot afford).

**Risk.** Low for numbers, but high for code clarity.

**Verdict: skip as code; keep as a design note** for §5 (batching): the moment sequences have ragged lengths, block tables and per-row position are the two ideas from serving stacks that actually transfer.

---

## 9. Chunked prefill

**What it is.** Split a long prompt into chunks processed over multiple forward passes, interleaved with decode steps of other requests.

**Evidence.** Sarathi-Serve (OSDI 2024) motivates chunked prefills for *throughput-latency trade-off in multi-request serving*, where decode iterations underutilize the GPU and long prefills cause head-of-line blocking. https://www.usenix.org/conference/osdi24/presentation/agrawal. And a 2025 measurement of the cost side: "chunked prefill will lower the end-to-end throughput by 14% when chunking the input length of 20,000 with a chunk size of 512" (PrefillOnly, arXiv 2505.07203) — chunking repeatedly re-reads the KV. https://arxiv.org/abs/2505.07203

**Expected win at this scale.** Negative. Our maximum prefill is 512 tokens — one pass, one set of weight reads. Chunking it into 4 × 128 multiplies weight traffic by 4 (≈32 MB extra per chunk boundary) for zero scheduling benefit.

**Effort.** M (needs prefill chunking + partial-cache handling).

**Risk.** None to equality (same math) if implemented right; the risk is that it silently costs 2–3× prefill time in a repo where prefill is cheap.

**Verdict: skip.**

---

## 10. Quantized or low-rank KV: MLA, cross-layer attention (CLA), YOCO

**What they are.** MLA (DeepSeek-V2) caches a joint low-rank latent `c_t^KV` per token instead of per-head K and V. CLA shares each KV projection across a group of `g` adjacent layers (CLA2, CLA3). YOCO caches K/V once (in a self-decoder) and reuses them in a cross-decoder.

**Evidence.**
- DeepSeek-V2 (2024, arXiv 2405.04434): MLA "reduces the KV cache by 93.3%" — against a dense MHA baseline, so the headline is not a matched-ablation number. https://arxiv.org/abs/2405.04434 (critical commentary: https://sebastianraschka.com/llm-architecture-gallery/mla/)
- CLA (NeurIPS 2024, arXiv 2405.12981): sharing KV across adjacent layers reduces cache size by ~2× (CLA2) / ~3× (CLA3) with small perplexity impact on 1B models; needs training from scratch. https://arxiv.org/abs/2405.12981; systematic follow-up: NAACL 2025 (https://aclanthology.org/2025.naacl-short.34.pdf).
- YOCO (NeurIPS 2024): caches once, cross-attends downstream. https://proceedings.neurips.cc/paper_files/paper/2024/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf

**Expected win at this scale.** Memory: 4.19 MB → ~2.1 MB (CLA2) or ~0.3 MB (MLA-like latent), i.e. a change in a number that is already irrelevant. Null hypothesis for speed: the compute you replace (K/V projections = 2×128×128 per layer) is tiny, and MLA *adds* absorption/re-projection work per step. These are pretraining-time architecture changes; they cannot be retrofitted to trained GPT-2 weights at all.

**Effort.** L (retrain).

**Verdict: skip as code.** One paragraph in the docs about CLA2 (share K/V between paired layers) is a good conceptual bridge to "why do serving stacks talk about MQA/GQA", and the repo's `n_head=8, head_dim=16` makes GQA/MQA trivially demonstrable if someone wants an attention-variant exercise.

---

## 11. Prefix / prompt caching across calls

**What it is.** Keep the post-prefill K/V for a given token prefix and reuse it when a later call starts with the same prefix (system prompt, few-shot examples), so only the suffix is prefilled.

**Evidence.** SGLang's RadixAttention (NeurIPS 2024) is the canonical formulation: a radix tree over prefixes, automatic reuse across calls and branches, large wins on structured programs and few-shot prompts. https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf (summary: https://www.lmsys.org/blog/2024-01-17-sglang/)

**Expected win at this scale.** One prefill, and with §4 applied a prefill of ≤512 tokens costs about one decode step's weight traffic (~32 MB) plus a 512×512 attention. So the saving is ~1–2 ms per call, real only if the harness makes many calls sharing a long prefix. At this context size the answer is "worth it only if you demo a chat loop with a long fixed system prompt."

**Effort.** S–M: a dict keyed by prefix tuple → (cache, length), plus a "longest matching prefix" trim. With the current roll-to-window behavior you must invalidate on roll.

**Risk.** Low numerically (reuse is exact if you reuse only complete-prefix states and never share across different prefixes). Be careful to `.clone()` if callers mutate in place — a classic aliasing bug once the cache is a preallocated buffer.

**Verdict: skip for this milestone / later as an exercise.** It is cheap and correct, but there is no shared-prefix workload in the repo today.

---

## 12. Speculative decoding (draft model, self-speculative, n-gram/EAGLE/Medusa)

**What it is.** A cheap proposer drafts `k` tokens; the target verifies them in one forward pass, accepting the matching prefix and correcting the first mismatch, preserving the target distribution (lossless with speculative *sampling*; exact with greedy).

**Evidence (this is the section where the 2024–2026 literature is most decisive).**
- **Small-model empirical study, EACL 2026** (Mainardi, Sandikci, Vanschoren, "An Empirical Study of Speculative Decoding for Small Language Models", targets 1–2B). Abstract: "drafting overhead, rather than draft quality, becomes the primary bottleneck fundamentally limiting acceleration of small models… traditional independent drafting fails completely… self-drafting methods achieve meaningful acceleration only when employing sufficiently efficient draft modules… retrieval-based methods with negligible computational overhead yield consistent gains." https://aclanthology.org/2026.eacl-long.255/ — the abstract supports the qualitative claim *directly*; the specific per-method numbers below come from a detailed secondary summary of the same paper because the PDF was unreachable in this run: EAGLE-2 1.81× (SmolLM2-1.7B), 1.70× (Qwen2.5-1.5B), 1.44× (Llama-3.2-1B); PLD (prompt lookup, training-free) 1.34× / 1.52× / 1.25×; independent tiny drafter (speculative sampling) **0.67× / 0.83×** (i.e. slower than baseline) with acceptance thresholds of ~77.5%–94% needed just to break even on the Qwen/SmolLM pairs; Lookahead 1.15–1.28×; REST 0.92–1.17×; Kangaroo 0.91–1.16×. https://research.elamur.ai/free/en/papers/mainardi-2026-empirical-study-speculative-decoding-small/ — *secondary source; primary PDF not retrievable here (disclosed limitation).*
- **Reference implementation and measured range:** PyTorch/gpt-fast (2024): "Although speculative decoding guarantees mathematically identical results… runtime performance varies: CodeLlama-34B + CodeLlama-7B ≈ 2× tokens/s on code; Llama-7B + TinyLlama-1B ≈ 1.3×." https://pytorch.org/blog/accelerating-generative-ai-2/
- **N-gram / retrieval drafting:** The N-Grammys (2024): learning-free drafts from model weights and context are rarely the exact top-1 prediction but often within top-k, so batched verification with beam-style proposals works; largest modest gains on structured/copy-heavy text. https://proceedings.mlr.press/v262/stewart24a.html. Prompt-lookup / ANPD (2024) and Cacheback (EMNLP 2025) cover the training-free family. https://aclanthology.org/2025.emnlp-main.1581.pdf
- **Self-speculative needs training:** EAGLE/EAGLE-2, Medusa, Kangaroo all require training auxiliary heads/adapters on target features (see the EACL study's method section: trained on ShareGPT on an A5500). Nothing here is a drop-in on a random-weight 14M model.

**Expected win at THIS scale.** Reason carefully, because this is the one case where the standard small-model intuition flips:
- The *cost* side argues **in favor**: a target pass at 14M costs ~32 MB of weight traffic ≈ 0.4 ms theoretical, and in eager PyTorch the step is dominated by ~150 kernel launches. Verifying 4 drafted tokens in one pass reads the weights once — the same bytes as decoding 1 token — so per-pass you can get several tokens for the cost of one, and drafting with n-gram lookup costs microseconds of CPU. On paper `speedup ≈ (1 + E[accepted]) / (1 + C_draft/C_target)` with tiny `C_draft` looks attractive.
- The *practical* side argues **against**: (a) the Python accept/reject loop and cache rollback add per-cycle CPU work that is comparable to a 1 ms step; (b) the default benchmark runs an *untrained* model where n-gram acceptance from the prompt will be near zero, and at 14M even a trained model's acceptance rate is unpredictable; (c) every implementation detail (branching, rollback of the static cache, per-row position) fights §2–§3; (d) the EACL result says drafting *overhead*, not draft quality, is the binding constraint for 1–2B targets — at 14M the target is cheaper still, so any neural drafter is strictly a loss, and even PLD's 1.25–1.5× will shrink.
- Realistic verdict: PLD over the last 2–4 tokens, on GPU, with the compiled static-cache decode step, could plausibly give ~1.1–1.3× on repetitive text and ≤1.0× on random-weight output. Not a headline win.

**Effort.** Learned: L (training pipeline, target features, tree attention) — out of scope. PLD: M (~120 lines: n-gram hash from prompt/context, multi-token forward with t+1 inputs, greedy accept loop, cache truncate).

**Risk to equality.** High for the current harness. Greedy speculative decoding *is* exact, but this repo samples with `torch.multinomial` at `temperature=1.0`. Lossless speculative *sampling* needs the accept/reject draws to consume the same RNG stream as plain sampling to be token-identical — not something you get for free, and `torch.manual_seed` inside the benchmark means the draw sequence is part of the contract. Any implementation should first target a greedy path (temperature 0), which the repo does not currently have.

**Verdict: later, and only PLD / n-gram, greedy, on a real checkpoint.** Skip independent drafters, EAGLE, Medusa, Kangaroo. Put the EACL 2026 finding in the docs verbatim — "for small models, drafting overhead, not draft quality, is the bottleneck" is the most useful sentence for readers of this repo.

---

## 13. Weight-only int8/int4 quantization (torchao)

**What it is.** Store linear weights as int8/int4 with per-channel (int8) or per-group (int4) scales; dequantize on the fly inside a fused kernel; activations stay bf16/fp32. Weight-only, so no activation calibration.

**Evidence.**
- torchao docs (updated 2026-03): `Int8WeightOnlyConfig` is listed as a stable workflow; int4 groupwise supports group sizes 256/128/64/32. Accuracy on Llama-3.1-8B: wikitext perplexity 7.3451 (int8 weight-only) vs 7.3315 (bf16) and winogrande 0.7340 vs 0.7380; checkpoint 9.1 GB vs 16.1 GB. https://docs.pytorch.org/ao/stable/workflows/inference.html
- gpt-fast (2024): int8 weight-only on LLaMA-7B, A100, compiled: 104.9 → 155.6 tok/s; crucially "the light-blue line (no torch.compile + int8) is actually much worse than even the fp16 performance… to take advantage of the perf benefits of int8 quantization, we need the kernels to be fused." int4 group-32: 196.8 tok/s but with accuracy degradation that needed GPTQ to limit. https://pytorch.org/blog/accelerating-generative-ai-2/
- **Hardware caveat for the target GPU:** the fast CUDA int8 path runs through `torch._int_mm`, which PyTorch's own issue tracker states is "only available for CUDA cards whose capability is higher than 8.0" — the GTX 1650 is 7.5 (Turing), and calling it there fails with `RuntimeError: _int_mm_out_cuda not compiled for this platform` (Windows builds also had it disabled in 2.3, later lifted). https://github.com/pytorch/pytorch/issues/130928 — so on the 1650 the int8-tensor-core route is unavailable, and you would be relying on Inductor fusing dequant+fp matmul, which reduces *bytes read* (25.9 MB → 13 MB for `lm_head`) but keeps fp compute. That is still a real bandwidth win in principle (*inference*), but I found no measurement at this size and would not promise it.

**Expected win at this scale.** On bandwidth alone, applying int8 to `lm_head` + blocks cuts ~32 MB of weight reads per token to ~16 MB: 1.5–1.9× in a purely bandwidth-bound regime. Neither the fused-kernel path on sm75 nor the eager (unfused) path is bandwidth-bound here, so expect between 1.0× and 1.5× and *measure*. On CPU, torchao's int8 runs (dynamic/weight-only) and typically helps a memory-bound batch-1 decode meaningfully. Do not bother with int4 at 14M — the gpt-fast post's own data shows int4 needs group-32 + GPTQ to hold accuracy, and an export/fine-tune story is disproportionate here.

**Effort.** S: `quantize_` in torchao, swap to `Int8WeightOnlyConfig`; but you then need a quantized reference for correctness (the fp32 path is no longer comparable), and adding torchao as a dependency to an educational repo is a real cost to weigh.

**Risk to equality.** High and unavoidable: quantized weights change every logit, so the fp32 vs int8 token streams diverge. Correctness must be checked int8-vs-int8, or with perplexity/quality where you have a trained checkpoint. Also note the benchmark currently builds a **random-weight** model, where quantization "quality" is meaningless; you need a checkpoint for this item to make any sense.

**Verdict: later — test on CPU first, treat GPU gain on the 1650 as unproven.** It is the only weight-side optimization in the list, which is why it is worth more attention than the KV-compression items it sits next to.

---

## 14. Sampling and early stopping (EOS stop, temperature, top-k/top-p, repetition penalty)

**What it is.** Full-`V` softmax every step; EOS check to stop early; standard filters; repetition penalty over the generated prefix.

**Evidence.**
- The cost structure is simple: softmax and sampling over 50,257 logits is ~50K ops — negligible next to 6.48M-param `lm_head` row reads; a top-k filter is one `torch.topk` over 50K → a few tens of microseconds. There is no published speed case for these; the reason to add them is output quality and stopping behavior.
- Repetition penalty / top-k / top-p / temperature: established practice (Holtzman et al. 2019 for nucleus sampling, https://arxiv.org/abs/1904.09751; CTRL's repetition penalty, Keskar et al. 2019); all are off-by-default knobs in every reference implementation. vLLM's `SamplingParams` documents the canonical set: https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html
- EOS stop: any production loop stops at EOS; here `generate()` has no EOS concept, and the model is intended to be trained on `data/data.txt` where 50256 is not special — so the *right* stop token must come from the tokenizer/training config, not be hardcoded.

**Expected win at this scale.** EOS stop cuts wall time proportional to the unused tail (commonly 20–50% of a long sample). Top-k/p and penalty: no measurable speed change, small constant cost. **Crucially, none of these change the decode-step cost**, so they are not in the same category as §2–§4.

**Effort.** S: a greedy path (`temperature == 0` → `argmax`, needed for §3, §6, §12 anyway), `top_k`/`top_p` filters, an optional `eos_id` early return, and an optional penalty loop that indexes only generated token IDs (keep it out of the `forward` path).

**Risk to equality.** None if the benchmark's default configuration (temperature only, same seed) is unchanged; but note that *any* change to the sampling code path changes RNG consumption and re-baselines the equality check. Add a `--greedy` mode with a deterministic reference and keep both.

**Verdict: implement the greedy path and EOS stop now (small, needed by everything else); top-k/top-p/repetition penalty later as quality knobs with no perf claims.**

---

## 15. Suggested order of work and how to measure

1. Add `--greedy` (temperature 0 via `argmax`) so the equality check has a numerically stable reference; also add a benchmark case with `max_new_tokens=700` so the window-roll branch is covered by `torch.equal`.
2. Apply §4 (`lm_head` last-position-only) — 3 lines, and re-baseline. Expect the naive path to get much faster and the reported speedup to shrink; explain that in the output.
3. Apply `@torch.inference_mode()` (§3, one line).
4. Implement the static cache with masking (§2) behind `use_static_cache`, compare eager-static vs eager-dynamic, and keep the condition "passed the same 200-token `torch.equal` test".
5. Add `torch.compile(decode_step, mode="reduce-overhead", fullgraph=True)` (§3) behind `--compile`; compare compiled vs eager with greedy; document that compiled numerics can differ by ULPs and that `torch.equal` is expected to hold at temperature 0 in practice but is not a bitwise guarantee under sampling.
6. Only then: §13 on CPU, §5 batching, §12 PLD — each with its own measurement, none of them assumed to help.

Measurement hygiene: the number that matters is *decode* ms/token, not the conflated benchmark. Run prefill and decode separately, warm up at least 10 steps before timing (compile and CUDA-graph capture happen inside the first calls), use `torch.cuda.synchronize()`, and report the median of ≥5 runs, on both CPU and GPU if both are available.

---

## Contradictions and disputes found

- **Static cache vs dynamic cache, eager mode.** PyTorch (2024) presents the static cache as key to speed; the independent GPT-2 124M profiler measured eager-static *slower* than eager-dynamic (7.26 vs 6.73 ms/token) and only worthwhile as a graph prerequisite. Both are consistent once you separate "static cache alone" from "static cache + compile/CUDA graphs" — but do not present a static cache as a standalone speedup.
- **KV compression payoff.** Quantization papers (KIVI/KVQuant/KVTuner 2024–2025) report near-lossless compression and large memory savings; MLSys 2025 serving measurements report that methods like H2O/GEAR *reduce* measured throughput because of per-step attention/quantization overhead. Different workloads (7B–70B, long context, large batches vs ours), but the systems measurement is the one that applies to this repo.
- **Speculative decoding for small models.** The classic framing (Leviathan 2022, gpt-fast 2024) is "always lossless, typically 1.3–2×"; the EACL 2026 small-model study finds independent drafting is *slower than baseline* (0.67–0.83×) for 1–2B targets and only retrieval-based drafting holds up. The cross-paper conflict is explained by target size: drafting overhead scales with drafter cost while target pass cost falls with target size.
- **MLA's headline "93.3% KV reduction"** is quoted everywhere; it is measured against dense MHA on a 67B model, and commentary notes it is not a matched MLA-vs-GQA ablation. Do not carry that number over as an architectural expectation; for this repo the honest statement is CLA2 = 2× sharing = 2.1 MB instead of 4.2 MB.

## Missing evidence / unresolved

- **No measurement was run in this task** (research-only; no shell tool). All "expected win at this scale" figures in §1 are arithmetic on the repo's shapes, not profiler output. Every win estimate should be confirmed with the repo's own harness before being published as a claim.
- **Primary PDF of the EACL 2026 small-model speculative study was not retrievable** in this run (ACL Anthology PDF timed out; `source_check` returned missing-evidence). Its abstract was retrieved from the ACL Anthology page and supports the qualitative conclusion; the per-method speedup numbers come from a detailed secondary summary. Treat those numbers as medium confidence.
- **GTX 1650 (sm75) int8 behavior** for torchao's `Int8WeightOnlyConfig` was not directly tested: PyTorch's `torch._int_mm` is documented as >sm80 and fails on sm75, but whether torchao/Inductor falls back to a useful fused dequant+fp path on sm75 in 2025–2026 releases is unverified. This is the single most decision-relevant unknown; it needs a 20-line local test (`lm_head` fp32 vs int8wo, batch 1, timed).
- **No credible head-to-head numbers** for `torch.inference_mode` vs `no_grad` on a model this small, and none for `torch.compile` on a 14M model specifically (only 124M/355M on a 2070 and 7B on an A100). Extrapolation in §3 is labeled as such.
- **`torch.compile` on Windows + sm75** (Triton availability, compile time, CUDA-graph capture in `reduce-overhead`) was not verified for the actual dev environment; compile-time cost on a 512-context model could exceed the entire benchmark's duration on first call.

## Sources

Kept:
- [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) — primary source for overhead-bound decode, static KV cache, compile `reduce-overhead`, int8 weight-only + fusion requirement, speculative-divergence range.
- [cuda-graph-decode-profiler (GPT-2 124M/355M, RTX 2070)](https://github.com/JohnScheuer/cuda-graph-decode-profiler) — the only consumer-GPU numbers at GPT-2 scale for eager-dynamic vs eager-static vs compile vs CUDA Graph.
- [An Empirical Study of Speculative Decoding for Small Language Models (EACL 2026)](https://aclanthology.org/2026.eacl-long.255/) and its [detailed summary](https://research.elamur.ai/free/en/papers/mainardi-2026-empirical-study-speculative-decoding-small/) — the decisive small-model evidence; abstract direct, numbers secondary.
- [torchao Quantized Inference docs](https://docs.pytorch.org/ao/stable/workflows/inference.html) — int8 weight-only accuracy/size baselines and supported recipes.
- [PyTorch issue #130928](https://github.com/pytorch/pytorch/issues/130928) — `torch._int_mm` requires compute capability >8.0 (why the 1650's fast int8 path is doubtful).
- [gpt-fast README](https://github.com/meta-pytorch/gpt-fast) — int8/int4/speculative reference numbers on A100.
- [H2O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469), [StreamingLLM](https://proceedings.iclr.cc/paper_files/paper/2024/file/5e5fd18f863cbe6d8ae392a93fd271c9-Paper-Conference.pdf) — the eviction/compression frontier and its long-context, large-model framing.
- [Rethinking KV Cache Compression Techniques for LLM Serving (MLSys 2025)](https://proceedings.mlsys.org/paper_files/paper/2025/file/26289c647c6828e862e271ca3c490486-Paper-Conference.pdf) — the throughput-cost side of compression.
- [PagedAttention](https://arxiv.org/abs/2309.06180) — block tables, stated for batch serving/fragmentation.
- [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) and [PrefillOnly](https://arxiv.org/abs/2505.07203) — chunked prefill's motivation and its measured cost.
- [DeepSeek-V2 / MLA](https://arxiv.org/abs/2405.04434), [CLA (NeurIPS 2024)](https://arxiv.org/abs/2405.12981), [YOCO (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/file/0df38cd13520747e1e64e5b123a78ef8-Paper-Conference.pdf) — architecture-level cache sharing; labeled retraining-required.
- [SGLang / RadixAttention](https://www.lmsys.org/blog/2024-01-17-sglang/) — prefix caching.
- [N-Grammys](https://proceedings.mlr.press/v262/stewart24a.html), [Cacheback](https://aclanthology.org/2025.emnlp-main.1581.pdf) — training-free drafting.
- [KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf), [KVTuner](https://arxiv.org/abs/2502.04420) — the KV-quantization claim being declined, with its scale.

Rejected/deprioritized:
- *Can LLMs Maintain Fundamental Abilities under KV Cache Compression?* (arXiv 2502.01941) — useful accuracy-degradation tables, but 7B-class models and long contexts; not decision-relevant at 512 tokens.
- *AdaptoServe* (2025) and *Medha* (2025) — adaptive chunking for multi-million-token serving; out of scale.
- *QuantSpec* (2025) — hierarchical quantized KV for self-speculative decoding; interesting but combines two things we are declining.
- *SmallKV* (NeurIPS 2025) — small-model-assisted KV compensation; still a 2048-prefill / batch-64 serving story.
- *titan007-A/gpt2-inference-engine* README — hand-built GPT-2 124M engine with a throughput table on an RTX 5050; a hobby port with one table and less transparent methodology than the profiler repo; read but not relied on.
- *Accelerated PyTorch inference with torch.compile on AWS Graviton* — CPU compile benefits in a different hardware regime (Graviton, larger models); not transferable evidence for a 1650.
- *Studying the Overhead of torch.compile() in LLM Inference* (Szablewski) — discusses compile overhead qualitatively (spot instances, compile time); adds no numbers at our scale.

## Next steps (for whoever writes the code)

1. Measure before implementing: run `benchmark_kv_cache.py` as-is on both devices and record decode ms/token separately from prefill; that one number decides whether §3's overhead story holds on the actual machine.
2. A 20-line experiment for §13: time a single `nn.Linear(128, 50257)` forward at batch 1, fp32 vs torchao int8 weight-only, compiled and eager, on both the 1650 and CPU. That settles the most decision-relevant unknown in this brief.
3. A 20-line experiment for §2/§3 combined: static-cache single-token decode step, eager vs `torch.compile(mode="reduce-overhead")`, 200 steps, on the 1650. Compare logits to eager with `allclose` and count token mismatches at temperature 1 — that quantifies the "risk to equality" column instead of guessing it.
