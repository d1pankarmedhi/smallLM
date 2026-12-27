# Research: Architecture-level improvements for smallLM (14.6M GPT-2 clone)

*Research brief, architecture decisions for a from-scratch GPT-2 clone (`E:/dev/AI/smallLM`).
Evidence gathered from primary sources (papers, reference implementations, PyTorch 2.7.1 source) and checked against the actual repo code. Where a figure is arithmetic on the repo's own config it is marked **(inference)**; where a claim comes only from a search-index summary it is marked as such.*

---

## 0. TL;DR — ranked verdict table

Rank order is "worth doing in *this* code", not "most modern".

| # | Change | Verdict | Params Δ | Effort | KV-cache risk | Strongest evidence |
|---|---|---|---|---|---|---|
| 1 | **Weight tying** (embedding ↔ lm_head) | **Implement now** | −6.48M (−44.5%) | ~3 LOC | none | Press & Wolf 2017; nanoGPT/GPT-2 tie by default |
| 2 | **`F.scaled_dot_product_attention`** replaces manual mask/softmax | **Implement now** | 0 | ~3 LOC net (deletes ~8) | medium (one-line causal guard) | PyTorch 2.7.1 dispatch source; nanoGPT uses it |
| 3 | **RMSNorm** | **Implement now** (low value, low risk) | −2,176 | ~12 LOC | none | Zhang & Sennrich 2019; LLaMA/Gemma/Qwen |
| 4 | **SwiGLU**, parameter-matched | Later | ≈0 | ~14 LOC | none | Shazeer 2020; Narang et al. 2021 |
| 5 | **RoPE** | Later (only worth it if context grows) | −65,536 | ~25 LOC + `start_pos` plumbing | medium | RoFormer 2021; **negative** at tiny scale (arXiv 2512.20877) |
| 6 | **Small vocabulary (10k–16k BPE)** | Later (separate experiment branch) | −≈5.2M, ~2× faster steps | ~60 LOC + tokenizer pipeline | none (tokenizer-level) | TinyStories kept top-10K vocab; arXiv 2407.13623 |
| 7 | **QK-norm** | Later (stability insurance only) | +0 | ~8 LOC | none | ViT-22B (2023); Gemma 2 soft-capping |
| 8 | **Depth recurrence / block weight sharing** | Later (experiment) | −≈0.8M | ~20 LOC | low | MobileLLM 2024 (+0.7–0.8% acc at 125M/350M) |
| 9 | **GQA / MQA** | **Skip** | −≈0.6M | ~15 LOC | medium | Ainslie et al. 2023; harmful on GTX 1650 (see below) |
| 10 | **Multi-token prediction** | **Skip** | +heads | ~50 LOC | none | Gloeckle et al. 2024; Aynetdinov & Akbik 2025 |
| 11 | **ALiBi** | **Skip** | −65,536 | ~20 LOC | medium | Press et al. 2021 |
| 12 | **Attention sinks / sliding window** | **Skip** | 0 | ~25 LOC | high (eviction) | StreamingLLM 2023/24 |
| 13 | **MLA (DeepSeek latent attention)** | **Skip** | cache only | ~100 LOC | high (cache rewrite) | DeepSeek-V2 2024; arXiv 2506.09342 (30M study) |

---

## 1. Codebase snapshot (what the code actually does)

Files read: `smalllm/config/config.py`, `smalllm/model/{lm,transformer,attention,mlp}.py`, `smalllm/tokenizer/tokenizer.py`, `README.md`.

- `n_embd=128`, `n_head=8` ⇒ **head_dim=16**, `n_layer=8`, `context_size=512`, `dropout=0.1`, `vocab_size=50257`.
- Blocks are pre-norm: `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`. MLP is `Linear(128→512) – ReLU – Linear(512→128) – Dropout`. Learned absolute position embeddings are **added** to token embeddings.
- Attention is **manual**: `q@kᵀ * head_dim**-0.5`, `masked_fill(mask==0, -inf)`, `softmax`, dropout, `@v`; a `tril` bool buffer of shape `(512, 512)` is registered.
- KV cache: per-layer `(k, v)` of shape `(B, n_head, S, 16)`; each decode step does `torch.cat([k_cache, k], dim=2)`. When `cache_pos >= context_size`, `generate()` **re-prefills** from the last 512 tokens (it does not evict or slide).
- `lm.py` already threads `start_pos` into position-embedding lookup — useful if RoPE is ever added.
- `lm_head` is **untied** and **has a bias** (50,257 extra params).

**Two discrepancies against the task brief worth flagging:**

1. The brief says attention uses "a single qkv projection matmul". The code actually has **three separate** `nn.Linear(128, 128, bias=False)` projections (`q_proj`, `k_proj`, `v_proj`) plus `out_proj` (with bias). Fusing them into one `c_attn` is a possible micro-optimisation, not an architecture change.
2. The task brief's "untied lm_head" is confirmed; GPT-2's own reference implementation and nanoGPT tie them, so item #1 below is a *restoration of GPT-2 behaviour*, not a deviation.

**The regime that matters.** `max_iters=5000`, `batch_size=32`, `context=512` ⇒ **81.9M tokens seen**. The dataset is a 277,308-character Gutenberg book ⇒ roughly **60–70k GPT-2 BPE tokens** (estimate; chars/4.2). That is on the order of **~1,100–1,400 epochs over the same text (inference)**. Two consequences shape every verdict below:

- The model is deep in the *overfitting*, not *capacity-starved*, regime. Anything that shares or regularises parameters (tying, block sharing, dropout) is more attractive than anything that adds capacity.
- With 50,257 vocabulary entries and ~70k total tokens, the average vocabulary entry is supervised **~1.4 times in the entire training set (inference)**; most entries are effectively untrained. The 12.9M vocab parameters are mostly dead weight — which is exactly what item #1 and item #6 address.

**Where the compute goes (inference, arithmetic on the repo config).** Per token, linear-layer MACs:
`lm_head = 128×50,257 = 6.43M`; body `= 8 × (4×128×128 + 2×128×512) = 1.57M`. The **output projection alone is ~4× the entire transformer body** and ~71–80% of per-token linear MACs. Attention-score MACs at full context add ≈1.05M/token. So this model is, computationally, a *vocabulary projection with a small transformer attached*.

**Where the parameters go (from README, verified against the code's module shapes).** Token embedding 6,432,896 (44.2%), lm_head 6,483,153 (44.5%) ⇒ **12,916,049 of 14,564,945 = 88.7%**. Blocks 1,583,104 (10.9%), position embedding 65,536, final LN 256.

---

## 2. Item-by-item

### 2.1 Weight tying of embedding and lm_head — **Implement now**

**What it is.** Use the same `vocab_size × n_embd` matrix as both the input lookup table and the output projection (`lm_head.weight = token_embedding_table.weight`, with `lm_head` bias removed). The model then has one set of token vectors that serves both "token → vector" and "vector → next-token logits".

**Evidence.** Press & Wolf, *Using the Output Embedding to Improve Language Models* (ACL 2017, [arXiv:1608.05859](https://arxiv.org/abs/1608.05859), [ACL Anthology](https://aclanthology.org/E17-2025/)): "Tying the input and output embeddings leads to an improvement in the perplexity of various language models" and "significantly reduces perplexity on both the validation set and the test set, but not on the training set". A secondary summary (alphaXiv) of the paper's PTB LSTM experiment reports 66M→51M parameters, validation perplexity 82.2→77.7, test 78.4→74.3 (**secondary source, medium confidence**). GPT-2's reference implementation, HuggingFace `GPT2LMHeadModel` (default `tie_word_embeddings=True`), and Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) all tie — nanoGPT literally does `self.transformer.wte.weight = self.lm_head.weight` and builds `lm_head` with `bias=False` (verified in [model.py](https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py)). So this repo's untied, biased head is a deviation *from* GPT-2, not a simplification of it.

**Expected effect at this scale.** Total parameters **14,564,945 → 8,081,792 (−44.5%)**, since the 6,483,153-parameter head (6,432,896 weight + 50,257 bias) collapses into the existing embedding. Per-token `lm_head` MACs are unchanged (the same matmul still happens), but every parameter now receives gradient from both the input and output path — which matters enormously when most vocabulary rows would otherwise see ~1 gradient signal. On a 70k-token corpus expect the validation loss to improve, or at minimum not regress, and overfitting to fall. In the tiny-data regime the regularising effect of tying is the main benefit, not the parameter saving (memory is not the constraint at 14M).

**Effort.** ~3 lines in `lm.py`: `nn.Linear(config.n_embd, config.vocab_size, bias=False)` and one assignment line after constructing both tables. Note: run the assignment *before* `self.apply(self._init_weights)` or accept that both names point at one tensor and init is idempotent (same tensor, same result).

**Risk.** No KV-cache impact. Training-stability risk is low. Two small gotchas: (i) tied parameters must not be double-counted by weight decay — `nn.Module.parameters()` already dedups, unlike naive `named_parameters()` lists; (ii) if you keep the `lm_head` bias the tie still works, but nanoGPT/GPT-2 drop it, and dropping it saves 50,257 params and one vector add; (iii) learning-rate scaling: with sharing, the embedding matrix receives gradients from two paths, so effective gradient magnitude per element rises — the existing `lr=1e-3` + grad-clip 0.5 should absorb this, but compare val loss against the untied baseline for one run.

**Verdict: implement now.** Best ratio of evidence-to-effort of anything in this document, restores GPT-2 semantics, and cuts the "mostly dead" parameter mass in half.

---

### 2.2 `F.scaled_dot_product_attention` replacing the manual mask — **Implement now**

**What it is.** Replace the manual `q@kᵀ`, `masked_fill`, `softmax`, `attn_dropout`, `@v` chain with one call to PyTorch's fused SDPA op, passing `is_causal=True` during prefill/full-forward and `dropout_p=config.dropout if self.training else 0.0`. PyTorch then dispatches at runtime to a Flash, memory-efficient (xFormers/CUTLASS), cuDNN, or math kernel.

**Evidence.** Karpathy's nanoGPT already uses exactly this ([model.py](https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py)): `F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=..., is_causal=True)`. The dispatch rules are in PyTorch 2.7.1 source ([`sdp_utils.cpp`](https://raw.githubusercontent.com/pytorch/pytorch/v2.7.1/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp)), and they matter a lot for *this* hardware:

- **Flash attention requires GPU architectures in `[sm80, sm120]`** ("Flash attention only supports gpu architectures in the range [sm80, sm120]"). A **GTX 1650 is Turing sm_75**, so Flash will **not** be selected on the target GPU. It would be selected on an RTX 30/40-series.
- **Memory-efficient attention supports `[sm50, sm120]`** — this is the backend a GTX 1650 actually gets (with fp16 under `torch.autocast`, since below sm80 the allowed dtypes are Half/Float only, not bf16).
- **Flash rejects `is_causal=True` when `seqlen_q != seqlen_k`** ("Flash attention does not support the is_causal flag when seqlen_q != seqlen_k"). That is *exactly* the cached-decode case (T=1, S=current cache length).
- Head-dim limits: Flash requires `q/k/v` last dim ≤ 256; memory-efficient requires the last dim to be divisible by an alignment (8 in fp16 on sm75, 1 in fp32). The repo's **head_dim=16 satisfies both**.
- Memory-efficient attention sets `supports_grouped_query_attention = false`; Flash sets it true. (Relevant to §2.9.)

**Expected effect at this scale.** The immediate win is **memory, not FLOPs**: the manual path materialises `(B, n_head, T, T)` scores. At the repo's training shape that is `32 × 8 × 512 × 512 = 67,108,864` floats = **268 MB in fp32 / 134 MB in fp16 for the score tensor alone (inference)**, before the `masked_fill` copy, the softmax output, the dropout mask, and the backward-saved tensors — comfortably >1 GB of transient activation memory for one attention layer at `B=32, T=512`. The fused kernels never materialise that matrix, which is a real win on a 4 GB GTX 1650 (and enables larger batch or context, or avoids allocator churn). Wall-clock speedup on sm_75 with `head_dim=16` should be modest (the kernels are tuned for bigger head dims and 1650 has no bf16), so do not expect a large step-time drop; expect it on sm80+.

**Effort.** Net **fewer** lines: delete the `tril` buffer registration (~6 lines) and the 6-line manual block, add a 3-line call. The one non-obvious line is the causal flag: `F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=(T == S))`. When `T == S` (training and prefill) causal masking is correct and required; when `T == 1 < S` (cached decode) the single query is the newest token and may attend all cached keys, so **pass `is_causal=False` and no mask**.

**Risk.** KV cache: structural cache code is untouched, but the causal-flag rule above is the one place to get it wrong — a naive `is_causal=True` on the `T=1` decode step either raises (Flash path) or silently masks every key but the first (math/mem-efficient path). Training stability: mathematically identical to the manual path; SDPA's fused kernels are deterministic in the forward but dropout RNG differs, so exact-loss parity between old/new code is not expected at bit level — verify with `dropout=0` + `allclose` on a fixed batch. Also note `attn_mask` and `is_causal` are mutually exclusive, and passing a float attention bias (see ALiBi §2.11) will fail the Flash filter `check_for_attn_mask` and force the slower paths. One tradeoff for an *educational* repo: the fused call hides the `softmax(QKᵀ/√d)V` that the README walks through. A reasonable compromise is to ship SDPA as the default and keep the manual block as a commented/`use_fast_attn=False` fallback for the lesson.

**Verdict: implement now.** Same result, less code, materially lower activation memory on the target GPU, and it is the single prerequisite for any later attention-mask or GQA experiment. Just document the `is_causal=(T==S)` rule and the sm80 gate.

---

### 2.3 RMSNorm — **Implement now (low value, low risk)**

**What it is.** A drop-in replacement for LayerNorm that divides by the root-mean-square of the activations and multiplies by a learned gain, skipping the mean subtraction and bias entirely. Same placement (pre-norm in `ln1`, `ln2`, and `ln_f`).

**Evidence.** Zhang & Sennrich, *Root Mean Square Layer Normalization* (NeurIPS 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)): "RMSNorm achieves comparable performance against LayerNorm but reduces the running time by 7%~64% on different models." It is the standard in essentially every 2023–2026 open model (LLaMA, Qwen, Mistral, Gemma — Gemma 2 states "we use RMSNorm (Zhang and Sennrich, 2019)").

**Expected effect at this scale.** Near-zero on quality (it is a re-parameterisation with weaker normalisation; the paper's own claim is "comparable"), and near-zero on speed at `n_embd=128` where LayerNorm's mean/variance over 128 elements is trivial. The real argument is didactic and structural: it removes 128 bias parameters per norm (17 norms ⇒ **−2,176 params**) and normalises the module used by every modern model, so later changes (QK-norm, etc.) reuse one class. If the model is ever trained with a higher LR, RMSNorm's implicit learning-rate adaptation is a mild plus.

**Effort.** ~12 lines total: a small `RMSNorm` class (weight parameter, `x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)`) in a new tiny module or `transformer.py`, then swapping `nn.LayerNorm` in `transformer.py` (2 places) and `lm.py` (1 place).

**Risk.** None to the KV cache. No weight decay / bias changes needed. Training stability is slightly *different* (no mean-centering) but with pre-norm + grad clip + lr 1e-3 this is well-trodden; keep `eps=1e-5`→`1e-6` and verify a run.

**Verdict: implement now** as a small, reversible, readability-neutral clean-up, but do not sell it as a quality win — at this scale it is table stakes, not a lever.

---

### 2.4 SwiGLU (parameter-matched vs the current 4× ReLU) — **Later**

**What it is.** Replace the two-matrix MLP with a gated one: `W₂ (SiLU(W₁x) ⊙ W₃x)`, i.e. a third matrix whose output gates the first. To stay parameter-matched with a 4× ReLU MLP (`2 × 128 × 512`), SwiGLU's hidden width must shrink to `8/3 × 128 ≈ 341` (round to 344 or 352 for kernel friendliness).

**Evidence.** Shazeer, *GLU Variants Improve Transformer* (2020, [arXiv:2002.05202](https://arxiv.org/html/2002.05202)) — the canonical experiment, with "all models matched for parameters and computation" on the segment-filling task; in the indexed table FFN_ReLU scores 1.997 (0.005) log-perplexity vs FFN_GELU 1.983 and FFN_Swish 1.994, with the SwiGLU variant the paper's recommended best (I could not extract the SwiGLU row itself from the HTML — **medium confidence on the exact delta**). Narang et al. 2021 (*Do Transformer Modifications Transfer...?*, [arXiv:2102.11972](https://arxiv.org/abs/2102.11972)): "SwiGLU and GeGLU improve performance on pre-training, fine-tuning, and supervised training without sacrificing any efficiency in terms of speed." At the tiny end, a 2026 small-LM ablation reports a parameter-matched 11.6M MLP-4x-GELU vs SwiGLU validation loss of 0.2770 vs 0.2763 (3 seeds each; **difference within noise**).

**Expected effect at this scale.** Small but consistently signed: order **0.5–1% relative perplexity** at matched parameters in the Shazeer/Narang regime, plausibly **less at 128-dim with 8 layers and 70k tokens**, where the MLP is only 131,712 of 14.6M parameters and fitting noise dominates. Compute is neutral: 3 matrices of width 344 cost `3×128×344 = 132,096` MACs/token vs `2×128×512 = 131,072` — a 0.8% increase (inference). It does *not* add parameters if you size it correctly; if you keep width 512 and just add a gate you silently add 50% MLP parameters and break the comparison.

**Effort.** ~14 lines rewriting `mlp.py`: `self.w1 = Linear(d, h, bias=False)`, `self.w3 = Linear(d, h, bias=False)`, `self.w2 = Linear(h, d, bias=False)`, `h = int(8/3 * d)` rounded to a multiple of 8 (344), forward `self.w2(F.silu(self.w1(x)) * self.w3(x))`. Drop the biases to make the parameter match clean (the current MLP has 640 bias params).

**Risk.** No interaction with the KV cache. No stability risk; `SiLU` is smooth and the gating is well-conditioned. The only "risk" is muddying a GPT-2-clone lesson with a non-GPT-2 MLP, and failing to match parameters so the comparison is unfair.

**Verdict: later.** Worth an A/B once tying + SDPA are in, because it is cheap and parameter-neutral, but the expected gain is inside seed noise at this scale; do not gate a release on it. If it is implemented, implement it *parameter-matched* and say so in the README.

---

### 2.5 RoPE — **Later; and only if the context length changes**

**What it is.** Replace the learned absolute position table with a per-head rotation applied to `q` and `k` before the dot product, so attention scores depend on *relative* offset `i−j` through complex phase, not on the absolute index. Position information then lives in the attention computation rather than in an added embedding vector.

**Evidence — mixed, and the small-scale evidence is negative.** RoFormer (Su et al., 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)) introduced it and it is the default in LLaMA/Qwen/Mistral/Gemma. But *Architectural Trade-offs in Small Language Models Under Compute Constraints* (Bhatti, Dec 2025, [arXiv:2512.20877](https://arxiv.org/abs/2512.20877)) does the exact A/B on a 3-layer, 128-dim, 4-head Tiny Shakespeare transformer: "**RoPE slightly underperforms learned embeddings in this small-model regime.** This suggests that techniques effective at large scale may not transfer downward without sufficient context length, data, and optimization budget." The table's numeric rows were not extractable from the HTML, so only the qualitative result is usable here. A separate small char-level positional-encoding comparison exists as a 2026 preprint but was not retrievable (HTTP 406), so I do not rely on it.

**Expected effect at this scale (context 512, trained on 512, evaluated on 512).** RoPE's real advantages are (a) relative-position inductive bias and (b) extrapolation beyond the training window. Here there is **no extrapolation to do** — the learned table has exactly 512 rows, the model is trained at 512, and `generate()` hard-truncates at 512. On the counter side, RoPE deletes 65,536 position parameters and, in principle, gives cleaner relative attention; but the only controlled small-scale measurement I found (above) says it *slightly loses* to learned embeddings in this regime. Net expectation at 512 context: **a wash, ±noise, with a small risk of a slight regression.** What RoPE *would* buy is the option to raise `context_size` to 1024+ later; note it buys nothing on its own — the data is a 70k-token book, and the model is trained on 512-token windows, so extending the window without more data mostly buys more overfitting.

**Effort.** ~25 lines: a `precompute_rope_freqs(dim, max_len)` buffer (cos/sin per position), an `apply_rotary(x, cos, sin)` helper that reshapes to pairs and rotates, two calls in `attention.py` (`q`, `k` only), plus deleting `position_embedding_table` and the `tok_emb + pos_emb` add in `lm.py`. **The integration work is plumbing `start_pos` into `CausalSelfAttention.forward`**: rotating `q`/`k` needs the absolute positions of the tokens in the batch, and the decode path calls the block with `T=1` and a `start_pos` that currently only `lm.py` knows.

**Risk.** KV cache: **the cache format does not change** (keys are rotated *before* being cached, so cached keys are already in the rotated frame), but if you rotate with the wrong offset during cached decode — e.g. using `arange(T)` instead of `arange(start_pos, start_pos+T)` — prefill and decode disagree and generation degrades in a way that loss curves do not show. That is the single most likely bug in this change. Training stability: no issue. For the educational repo, RoPE also removes the "positions are added to embeddings" diagram that the README currently teaches.

**Verdict: later** — and only as a pair with a context-length increase (or as an optional config flag for people who want to see it). At the default 512, there is no measured benefit and one measured small regression, so "implement now" is not supportable. If implemented, add a test that prefill==cached-decode logits match.

---

### 2.6 Small-vocabulary tokenizer tradeoffs (the 50k-vocab question) — **separate, high-impact experiment (later)**

**What it is.** The default uses the fixed GPT-2 BPE vocabulary of 50,257 entries at `n_embd=128`, so the embedding + head occupy **88.7% of all parameters** and the output matmul is **~4× the transformer body per token**. The alternative is a smaller BPE (8k–16k) trained on the corpus, or truncating an existing vocabulary's merge table, which cuts both parameters and per-token FLOPs proportionally while preserving GPT-2 *behaviour* (next-token modelling on raw text) at the cost of GPT-2 *identity* (byte-for-byte tokenizer compatibility).

**Evidence.**
- *Scaling Laws with Vocabulary* (Liu et al., NeurIPS 2024, [arXiv:2407.13623](https://arxiv.org/abs/2407.13623)): "the optimal vocabulary size depends on the compute budget, with larger models requiring larger vocabularies… Most LLMs, however, use insufficient vocabulary sizes." This is the direction that says **big model → big vocab**; the contrapositive is that small models are the case where a 50k vocab is most likely over-provisioned.
- *TinyStories* (Eldan & Li, 2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)) is the closest direct experiment to this repo's scale: models from **1M to 35M parameters**, hidden dims 64–256, down to 8 layers, and the vocabulary was *explicitly shrunk*: "We use GPT-Neo tokenizer but only keep the top **10K** most common tokens." Those sub-10M models produce coherent English when trained on enough data.
- The counterweight, also from TinyStories: those small models needed a *large* dataset (millions of stories) to do well. A single 277KB book is nowhere near that, so a smaller vocabulary here is not a free win — it is a different bias/variance trade.

**Expected effect at THIS scale (arithmetic, inference).** With a 10,000-entry vocabulary:
- tied parameters: 8,081,792 → **≈2,933,000** (embedding 1.28M + blocks 1.583M + pos 65.5k + norms), a further **−64%** after tying;
- per-token linear MACs: from ~8.0M to ~(1.28M + 1.57M) = **≈2.85M** plus attention (~1.05M at T=512) ⇒ roughly **2× fewer MACs per training step**, and a training step that is ~55–60% attention+body instead of ~80% vocabulary projection;
- supervision density: with ~70k training tokens over 10k entries, average ~7 observations/entry instead of ~1.4 ⇒ far fewer near-random embedding rows.
- Cost: sequences get longer (tokens per character roughly 1.5–2.5× higher for a 10k vocab vs GPT-2's), so the *window* of 512 tokens covers less text; and the repository loses its "same tokenizer as GPT-2, so you can compare with tiktoken" framing, plus `main.py`/checkpoint pipelines change.

**Effort.** Not a code-line question: ~40–80 LOC of new code (train a BPE with `tokenizers`/`sentencepiece` on `data/data.txt`, a new `Tokenizer` class with `encode/decode/vocab_size`, save `tokenizer.json`, make `Tokenizer` injectable in `Config`) **plus a dependency the repo deliberately avoids** (it currently depends only on tiktoken) and a pipeline for training/loading the tokenizer artifact. That is why it is "later", even though its expected effect is larger than every other item here.

**Risk.** No KV-cache risk. No training-stability risk (only a changed token distribution). Real risks are scope/educational: a smaller vocab makes "a GPT-2 clone" less GPT-2, and a tokenizer trained on one 277KB book will be idiosyncratic (many proper-noun merges, poor generalisation to any other text). Keep it **behind a config switch** on a branch and compare validation loss **per character (bits-per-byte)**, not per token — perplexity across vocabularies is not comparable, and comparing token-level loss would make the small-vocab model look better than it is.

**Verdict: later, as a standalone experiment.** Do not bundle it with the architecture PRs. If the repo's goal is "a readable GPT-2", tying (item #1) captures most of the *parameter* win while keeping the GPT-2 vocabulary; the small-vocab change is the one that captures the much larger *compute and data-efficiency* win, and it deserves its own write-up with bits-per-byte numbers.

---

### 2.7 QK-norm — **Later (insurance, not a gain)**

**What it is.** Apply a normalisation (RMSNorm/LayerNorm, per head) to the queries and keys *before* the attention dot product, i.e. `softmax[q̂ k̂ᵀ/√d]` with `q̂ = norm(q)`. It caps the growth of attention logits, which otherwise drift up during long training and make the softmax saturate (one-hot, near-zero gradient).

**Evidence.** Dehghani et al., *Scaling Vision Transformers to 22 Billion Parameters* (2023, [arXiv:2302.05442](https://arxiv.org/html/2302.05442v1)) is the canonical source: "we observed divergent training loss after a few thousand steps… It was caused by extremely large values in attention logits, which lead to (almost one-hot) attention weights with near-zero entropy. To solve this, we adopt the approach of Gilmer et al. (2023), which applies LayerNorm to the queries and keys before the dot-product attention computation." And: "Without normalization, attention logits quickly grow to over 50000 in magnitude… With the QK-normalization, the higher 1e-3 learning rate remains stable." Gemma 2 ([arXiv:2408.00118](https://arxiv.org/html/2408.00118v2)) instead uses **logit soft-capping** (`logits ← soft_cap · tanh(logits/soft_cap)`, caps of 50.0 on attention and 30.0 on the final layer) for the same family of problems; my extraction of that page did not surface the string "QK-norm", so I only claim the soft-cap and RMSNorm parts from it. Rybakov ([arXiv:2410.16682](https://arxiv.org/html/2410.16682), 2024) studies "growth of logits in attention layers" as a source of instability in an 830M model with elevated learning rates.

**Expected effect at this scale.** The evidence for instability is from 8B-parameter models and from 830M models trained at deliberately high LR. At 14.6M parameters — head_dim 16, `lr=1e-3`, 5000 steps, grad clip 0.5, dropout 0.1 — the failure mode is unlikely to be reached; the repo's losses are stable by construction. Expected quality change: approximately zero (it strictly constrains the attention distribution; at small scale you don't need the constraint). Think of it as an 8-line insurance policy that becomes relevant only if you raise the learning rate, deepen the network, or train much longer.

**Effort.** ~8 LOC: reuse the RMSNorm class on `q` and `k` per head (shape `(B, H, T, head_dim)`) right after the reshape and before the rotation (if RoPE exists) / dot product. Note the eps and whether the learnable gain is per-dim or per-head (a scalar gain per head is the usual choice).

**Risk.** No KV-cache risk (it is a per-token normalisation of q and k, applied before caching). No stability risk. Small numerical risk: normalising `k` changes the effective temperature of the softmax, so the scale `1/√head_dim` may need attention if you ever combine it with a different init.

**Verdict: later.** Not justified by evidence at this size; add it only as a companion to a QK-norm/soft-capping discussion or if the training loop is changed to larger LR/depth.

---

### 2.8 Depth recurrence / block weight sharing — **Later (experiment)**

**What it is.** Reuse the same transformer block(s) across several "virtual" layers: either loop over a shared block (Universal-Transformer style, `x = block(x)` ×N) or share weights between adjacent layers (MobileLLM's "immediate block-wise weight sharing"). Parameter count then grows with *width* rather than *depth*.

**Evidence.** MobileLLM (Liu et al., ICML 2024, [arXiv:2402.14905](https://arxiv.org/abs/2402.14905)): "deep and thin architectures, coupled with **embedding sharing** and grouped-query attention… attain a 2.7%/4.3% accuracy boost over preceding 125M/350M state-of-the-art models", and "immediate block-wise weight-sharing… no increase in model size and only marginal latency overhead… further accuracy enhancement of 0.7%/0.8%". Note that this is 125M+ evidence for **embedding sharing** (which at this scale is essentially item #1's tying idea), and depth-sharing is an *additional* small gain on top. Earlier: ALBERT (2019) showed cross-layer parameter sharing at BERT scale; Universal Transformers (2018) introduced the looped form.

**Expected effect at this scale.** Halving distinct block parameters (e.g. 8 layers built from 4 shared blocks) frees ~0.79M params and, more relevantly for a 70k-token corpus, imposes a strong regulariser on a model that is running ~1,100 epochs. That could *improve* validation loss in this regime, unlike anything that adds capacity. But it is a coin flip, the evidence is at 125M+, and it makes the repo materially less readable: the block diagram becomes a loop, `n_layer` stops meaning "distinct blocks", and checkpoints/layer-indexed caches need care.

**Effort.** ~20 LOC to loop over a shared `nn.ModuleList` (or share adjacent blocks), plus README changes. Must decide whether the KV cache still has one `(k,v)` per *application* of the block (it must — the same weights at different depths have different activations); `lm.py`'s `new_kv_cache.append(...)` already appends per application, so the cache shape is unchanged only if you append at each application, not each unique block.

**Risk.** KV cache: low but real if the block list is compared by identity/index; keep cache indexing by *application step*, not by shared module. Training stability: no known issue (shared layers get pooled gradients, which can change effective LR; tune if needed).

**Verdict: later, experiment branch only.** Interesting for a "how small can this be" study, not for the reference implementation. If tried, the natural first step is *embedding* sharing (item #1), which the same paper also lists.

---

### 2.9 Grouped-query / multi-query attention — **Skip**

**What it is.** Reduce the number of key/value heads below the number of query heads: MQA uses 1 KV head, GQA uses `g` KV heads with query heads grouped onto them. The point is smaller KV cache and less K/V projection work at inference.

**Evidence.** Ainslie et al., *GQA* (EMNLP 2023, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)): MQA "drastically speeds up decoder inference" but "can lead to quality degradation", and "uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA". MobileLLM lists GQA as part of its small-model recipe at 125M–350M.

**Expected effect at this scale.** Essentially none, and slightly negative on this hardware. The KV cache for the default config is `2 × 8 layers × 512 × 128 × 2 bytes (fp16) ≈ 2 MB` (inference) — already negligible; GQA with 2 KV groups would make it ~0.5 MB, a saving no one will notice. Quality: at `n_embd=128` with 8 heads of dim 16, dropping to 2 KV heads makes each KV head serve 4 query heads, and there is little head-dimension capacity to share; the GQA paper's quality claim is "close to MHA" after *uptraining* a large model, not "better at 14M". And on a GTX 1650 (sm_75) there is a concrete penalty: PyTorch's memory-efficient attention kernel — the one this GPU uses, per §2.2 — sets `supports_grouped_query_attention = false`, so **adding GQA would push attention off the fused kernel onto the math path** and could make training *slower* while also complicating the cache reshape.

**Effort.** ~15 LOC (K/V projection widths `n_kv_head*head_dim`, reshape, `repeat_interleave`, adjust cache shape and `truncate` logic).

**Risk.** Medium: it changes the KV cache shape (the tensor layout is no longer "same shape as q"), so every cache consumer — the `cat`, the `S = k.shape[2]`, the generation loop — has to be revisited. No stability risk.

**Verdict: skip.** No measured benefit at 14M / 512 context, a real kernel-dispatch regression on the target GPU, and non-trivial cache churn. Revisit only if the model is scaled to ≥100M or served with long-context, memory-bound decoding.

---

### 2.10 MLA (DeepSeek multi-head latent attention) — **Skip**

**What it is.** Compress K and V into a low-dimensional latent vector `c_KV` per token (down-projection shared across heads), cache only that latent, and up-project to per-head K/V on the fly; a decoupled RoPE component is carried separately so the positional part still rotates. DeepSeek-V2 (2024, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) introduced it and reports large KV-cache savings at frontier scale.

**Evidence at small scale.** *Latent Multi-Head Attention for Small Language Models* (Dandekar, Jun 2025, [arXiv:2506.09342](https://arxiv.org/abs/2506.09342)) is a direct small-scale study: 30M-parameter GPTs on 100k synthetic stories; "MLA+RoPE with half-rank latent dimensions (r = d/2) achieves a 45% KV-cache memory reduction while incurring only a 0.3% increase in validation loss", and "RoPE is crucial for MLA in small models: without it, MLA underperforms vanilla attention by 3-5%, but with RoPE, it surpasses vanilla by 2%." The headline claim is explicitly about *memory-constrained deployment* and A100 inference speed (1.4× vs full-rank MLA).

**Expected effect at this scale.** The benefit is KV-cache memory, and this model's whole KV cache is ~2 MB (§2.9). A 45% reduction of 2 MB is 0.9 MB — irrelevant on a 4 GB GPU with a 14M model. Note also the study's own numbers: 45% cache saving still required **adding RoPE** to recover quality, and the quality claim is "essentially matching MHA" (±0.3%), not improving it. Cost: ~100 lines of new projections, a different cache object, per-layer latent-rank config, and the single most conceptually complex thing in this document — in a repo whose stated goal is to be readable in one sitting.

**Effort.** ~80–120 LOC plus cache rewrite; new config fields (`kv_lora_rank`, `rope_dim`); new tests.

**Risk.** **High** for the KV cache: the cache no longer holds `(k, v)` shaped like the attention inputs; `generate()`'s `torch.cat`, `S = k.shape[2]`, `new_kv_cache` plumbing and the README's cache walkthrough all change. Training stability: fine if RoPE is included.

**Verdict: skip.** The small-scale paper is real and well done, but its benefit (KV-cache memory) is the one resource this repo does not lack, and its cost is the exact property (readability) the repo optimises for.

---

### 2.11 ALiBi — **Skip**

**What it is.** Drop positional embeddings entirely and add a static, head-specific linear penalty to attention scores proportional to the distance `|i − j|`: `score + m_h · (−|i−j|)`. It is a strong recency bias and enables length extrapolation without learned position parameters.

**Evidence.** Press, Smith & Lewis, *Train Short, Test Long* (ICLR 2022, [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)): a 1.3B model "trained on input sequences of length 1024 that extrapolates to input sequences of length 2048, achieving the same perplexity as a sinusoidal position embedding model trained on inputs of length 2048 but training 11% faster and using 11% less memory". The win, as stated, is **extrapolation** and constant-time-per-position training. BLOOM used it; the field has since largely moved to RoPE.

**Expected effect at this scale.** Zero-to-negative: the model trains *and* is evaluated at 512 (`generate()` truncates to 512), so there is no longer sequence to extrapolate to, and a recency bias at 512 context on a 70k-token book is an inductive-bias change with no measured upside at 14M. Also, ALiBi's bias is an **additive float attention mask** — and PyTorch's Flash-attention path rejects any explicit `attn_mask` (`check_for_attn_mask`), so on sm80+ it would disable the fast kernel; the score tensor also can't be avoided as cleanly. With a KV cache, ALiBi needs per-step relative-position slicing (a `(T, S)` bias built from cache length), which is extra generation-path logic for no measured gain.

**Effort.** ~20 LOC: slopes per head, bias construction in `attention.py`, generalize to arbitrary `S` during decode, drop the position table.

**Risk.** Medium: the decode path must build the bias for `(T, S)` shapes (prefill square, decode 1×S); an off-by-one in the relative-position offset is silent. No stability risk.

**Verdict: skip.** ALiBi's case is extrapolation, and this repo has fixed 512 context with a learned table that is already adequate; RoPE is the more standard option if positions are ever revisited.

---

### 2.12 Sliding-window attention / attention sinks (StreamingLLM) — **Skip**

**What it is.** "Window attention" keeps only the most recent `w` KV entries and evicts older ones; StreamingLLM observes that evicting *all* early tokens collapses the model because the first few tokens act as **attention sinks** (the model dumps surplus probability mass on them), and fixes this by permanently retaining ~1–4 initial "sink" tokens alongside the window. The repo currently sidesteps the whole problem by **re-prefilling** the last 512 tokens when the cache fills.

**Evidence.** Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (ICLR 2024, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)): "window attention… the model collapses once the sequence length exceeds the cache size, i.e. even just evicting the KV of the first token"; keeping 1–4 initial tokens plus the recent window restores streaming stability ("4+4092" cache configurations are studied; a learned sink token is proposed as an alternative). The result is explicitly about **illimitably long streaming** with models trained on shorter windows.

**Expected effect at this scale.** None directly, because the model has 512 learned absolute position embeddings — it has no representation for position 512+, so eviction cannot buy quality, and "streaming" already works by re-prefill at the cost of O(512) recomputation per token beyond the window (trivial at 14.6M). The only borrowable idea is the *sink* (retain the first k positions), which matters if the model is ever trained with a sliding window and longer sequences; that is a different model, not a change to this one. So: the honest answer is that the repo's "re-prefill" is already the correct behaviour for a fixed-context absolute-position model.

**Effort.** ~25 LOC (eviction policy + sink retention in the cache handling and `generate()` loop), and the training-side benefit only appears if the model is *trained* with windowed attention and a sink token, which would change `context_size`, the position table, and the data pipeline.

**Risk.** High for the KV cache by construction: it changes what the cache holds and how eviction interacts with `mask`/`S`/`cache_pos`; any mistake is silent, as it is *supposed* to produce valid-looking (but degraded) output. No training-stability risk if done right.

**Verdict: skip.** No benefit at fixed 512 context; an eviction path is more code and more ways for the cache to be subtly wrong; and the repo's existing re-prefill is simpler and correct. Revisit only if `context_size` is raised and the model trained with a window.

---

### 2.13 Multi-token prediction — **Skip**

**What it is.** Train the model to predict the next `k` tokens from each position using `k` output heads (or `k` positions offset into the same head), instead of only the next one. The stated benefits are denser training signal and faster speculative generation.

**Evidence.** Gloeckle et al., *Better & Faster Large Language Models via Multi-token Prediction* (ICML 2024, [PMLR](https://proceedings.mlr.press/v235/gloeckle24a.html)): at 7B, "multi-token prediction largely outperforms next token prediction" on code benchmarks, and gives self-speculative decoding. But the small-model evidence is cautionary: Aynetdinov & Akbik, *Babies Learn to Look Ahead: Multi-Token Prediction in Small LMs* (BabyLM 2025, [ACL Anthology](https://aclanthology.org/2025.babylm-main.41/)): "While MTP was shown to improve downstream performance and sample efficiency in large language models, **smaller language models (SLMs) struggle with this objective**"; with a curriculum "**even 130M-parameter models** benefit… gains hold even under severe data constraints". Their smallest model is 130M — **nine times larger than this repo's 14.6M** — and it needed a curriculum over the training objective to benefit at all.

**Expected effect at this scale.** Unknown and probably negative without a curriculum: at 14.6M with a 50k vocab, each extra head is another 6.4M-parameter vocabulary projection, which is absurd relative to the 1.58M-parameter body (if heads are untied); sharing the head across `k` positions avoids that but the loss weighting and the curriculum are the whole trick. Meanwhile the repo's evaluation (per-token loss, KV-cache speedup benchmark) has no natural place to show MTP's speculative-decoding win.

**Effort.** ~50 LOC: `k` logits, shifted target windows, loss weighting (often a decaying weight for further offsets), curriculum schedule in `train.py`, and the dataset producing `k`-step targets. The KV cache is unaffected for the main head.

**Risk.** No KV-cache risk for standard decoding; training stability risk is *the* issue (small models reportedly learn to ignore the auxiliary heads unless the curriculum is tuned — i.e. you can spend the effort and gain nothing).

**Verdict: skip** for this repo. The evidence at the relevant scale is thin and the smallest verified benefit is at 130M with a curriculum. If the goal were "evaluate MTP", this dataset (~70k tokens) is too small to say anything trustworthy.

---

## 3. Bonus low-risk items the brief did not ask about

- **GPT-2 residual scaled init.** The repo uses `Normal(0, 0.02)` for every Linear; GPT-2/nanoGPT additionally scale the residual-output projections by `0.02/√(2·n_layer)` (`for pn,p in named_parameters(): if pn.endswith('out_proj.weight') or pn.endswith('c_proj.weight'): normal_(p, 0, 0.02/sqrt(2*n_layer))`). ~3 LOC in `_init_weights`, no API change, makes deep pre-norm stacks better conditioned. Worth doing alongside item #1.
- **`torch.cat` cache allocation.** Each decode step allocates a new `(B,H,S,d)` K and V via `torch.cat` — O(S) copy per token and allocator churn. A preallocated static cache `(B,H,context_size,d)` written by index (`k_cache[:, :, pos] = k`) is ~10 LOC, fixes the allocation churn, and cancels the need for `torch.cat` in the loop. It doesn't change the model (not an architecture change, but it is the single cheapest speed win in the generation path).
- **Optional `use_fast_attn` flag** so the manual implementation stays in the repo as the teaching artifact while SDPA is the default (see §2.2).

---

## 4. Suggested PR-sized sequence

1. **PR A — weight tying** (3 LOC) + a one-line `print` of the parameter count in the README table; run the 5000-step baseline before/after, compare val loss. Gates: checkpoint loads, `generate()` unchanged.
2. **PR B — SDPA** with `is_causal=(T==S)` and `use_fast_attn` flag; add an `allclose` test (dropout=0) that fast and manual paths agree on logits, and a benchmark of peak memory on the 1650. Gates: the `benchmark_kv_cache.py` numbers and the manual path stay.
3. **PR C — RMSNorm + residual scaled init** (each ~10 LOC, no API change).
4. **PR D — experiments (optional, branch)**: SwiGLU parameter-matched, RoPE (+ `start_pos` in attention), QK-norm — each as an A/B with the same seed budget.
5. **PR E — small-vocab experiment (separate branch)**: 10k BPE trained on the corpus, report **bits-per-byte**, not perplexity.

The two changes that are *not* justified by evidence at this scale — GQA, MLA, ALiBi, attention sinks, MTP — should get a short paragraph in the README saying why they are absent, so their absence reads as a decision rather than an oversight.

---

## 5. Contradictions

- **RoPE at small scale.** Large-model practice (RoFormer; every modern LLaMA-family model) says RoPE is the default, but the only controlled tiny-scale A/B I found (Bhatti 2025, 3 layers/128 dim/4 heads, Tiny Shakespeare) reports RoPE *slightly worse* than learned absolute embeddings in that regime. These are not reconcilable from the public text (the table's numbers were not extractable), so both are recorded: the large-scale prior is positive, the one small-scale measurement is negative. I follow the measurement for *this* scale. (Dandekar 2025 likewise found RoPE *crucial* inside MLA at 30M — i.e. RoPE's value can be conditional on the rest of the architecture.)
- **Vocabulary size.** *Scaling Laws with Vocabulary* says larger models deserve larger vocabularies (which argues against cutting from 50k at 14M), while *TinyStories* deliberately cut GPT-Neo's vocabulary to its top 10K for models of 1–35M parameters and got coherent text. Reconciled by the data axis: TinyStories had far more training text than this repo's 277KB, so "small vocab is fine" there does not transfer as "small vocab is enough" here. The direction of the parameter/compute argument is nonetheless unambiguous at this scale.
- **GQA at small scale.** MobileLLM includes GQA in its sub-billion recipe, while the PyTorch dispatch source shows GQA is unsupported by the memory-efficient kernel that this repo's GPU (sm_75) relies on. The implementation-level fact wins for this exact code/hardware.

## 6. Missing evidence

- **No measured numbers for RoPE vs learned at 128-dim / 512-context / 70k-token text** — the closest (Bhatti 2025) is a different dataset (Tiny Shakespeare chars) and the table values were not retrievable. Anyone implementing RoPE should A/B it on this repo rather than trust either prior.
- **No measured numbers for SwiGLU at ~15M parameters** from the primary paper (Shazeer's table is segment-filling at larger widths; the exact SwiGLU row could not be extracted, and the one small-LLM ablation found is at 11.6M on a different task with a difference within seed noise).
- **No experiment on weight tying specifically at 14M with 50k vocab and ~70k training tokens** — Press & Wolf is an LSTM at 51–66M; GPT-2/nanoGPT tie but are larger and better-fed. The expected benefit here is extrapolated from two directions (param count math + overfitting regime) and should be confirmed by a baseline run.
- **Source-check limitation.** A `source_check` call on the weight-tying claim returned `missing-evidence` (no passages retrieved) even though it returned the relevant top sources (Press & Wolf; nanoGPT's `model.py`; a nanoGPT PR titled "Tie LM Head Weight to Token Embedding to match official GPT2 Code"). I verified the claim directly against nanoGPT's raw `model.py` and the ACL Anthology abstract instead. Similarly, the exact validity of `is_causal` for non-square causal attention under the *memory-efficient* backend on sm75 was not read line-by-line; I only verified the explicit Flash-path rejection plus the general rule that `T=1` decode needs no mask.
- **Dataset token count** (~60–70k) is estimated from character count, not measured; the "~1.4 observations per vocab entry" figure depends on it and is an order-of-magnitude statement, not a precise statistic.
- **Data leakage / checkpoint details** of the existing `benchmark_kv_cache.py` run were not needed for this brief and were not inspected.

## 7. Sources

Kept:
- Karpathy, nanoGPT `model.py` (https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py) — verified weight tying, `bias=False` lm_head, SDPA usage, GPT-2 residual scaled init, vocab padded to 50304. The reference implementation closest to this repo.
- Press & Wolf, *Using the Output Embedding to Improve Language Models* (https://arxiv.org/abs/1608.05859; ACL Anthology https://aclanthology.org/E17-2025/) — primary evidence for weight tying.
- PyTorch 2.7.1, `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` (raw source on GitHub) — authoritative for Flash (sm80–sm120), memory-efficient (sm50–sm120), `is_causal` non-square rejection, head-dim limits, dtype limits, GQA support flags. Version matches the repo's pinned PyTorch 2.7.1.
- Bhatti, *Architectural Trade-offs in Small Language Models Under Compute Constraints* (https://arxiv.org/abs/2512.20877) — the negative small-scale RoPE result and the "attention dominates MLPs per FLOP at small scale" context.
- Dandekar, *Latent Multi-Head Attention for Small Language Models* (https://arxiv.org/abs/2506.09342) — the 30M MLA study (45% cache reduction, 0.3% loss increase; RoPE crucial).
- Liu et al., *Scaling Laws with Vocabulary* (https://arxiv.org/abs/2407.13623) — vocab-size scaling direction.
- Eldan & Li, *TinyStories* (https://arxiv.org/abs/2305.07759) — 1–35M models, top-10K vocab. Closest scale precedent.
- Liu et al., *MobileLLM* (https://arxiv.org/abs/2402.14905) — embedding sharing, block-wise weight sharing, GQA in the sub-billion regime.
- Dehghani et al., *Scaling Vision Transformers to 22 Billion Parameters* (https://arxiv.org/html/2302.05442v1) — QK-norm rationale and "attention logits over 50000".
- Zhang & Sennrich, *Root Mean Square Layer Normalization* (https://arxiv.org/abs/1910.07467) — primary RMSNorm claim.
- Shazeer, *GLU Variants Improve Transformer* (https://arxiv.org/html/2002.05202) — SwiGLU, parameter/compute-matched setup.
- Narang et al., *Do Transformer Modifications Transfer Across Implementations and Applications?* (https://arxiv.org/abs/2102.11972) — SwiGLU/GeGLU improving over ReLU in pre-training and fine-tuning.
- Gemma Team, *Gemma 2* (https://arxiv.org/html/2408.00118v2) — RMSNorm/GeGLU in the modern stack; logit soft-capping.
- Press et al., *Train Short, Test Long (ALiBi)* (https://arxiv.org/abs/2108.12409) — ALiBi's actual claim is extrapolation.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (https://arxiv.org/abs/2309.17453) — sink/sliding-window mechanics.
- Ainslie et al., *GQA* (https://arxiv.org/abs/2305.13245) — MQA quality degradation, GQA "close to MHA".
- Gloeckle et al., *Better & Faster LLMs via Multi-token Prediction* (https://proceedings.mlr.press/v235/gloeckle24a.html) and Aynetdinov & Akbik, *Babies Learn to Look Ahead* (https://aclanthology.org/2025.babylm-main.41/) — MTP evidence and its 130M floor for small models.
- Repository files read: `README.md`, `smalllm/config/config.py`, `smalllm/model/{lm,transformer,attention,mlp}.py`, `smalllm/tokenizer/tokenizer.py`.

Rejected/deprioritized:
- *An Empirical Comparison of Positional Encoding Methods in a Small Character-Level Transformer* (Research Square preprint, 2026) — directly on-topic but content not retrievable (HTTP 406); not relied on.
- DeepSeek-V2 (arXiv:2405.04434) — cited only as MLA's origin; its numbers are at a scale that does not transfer.
- alphaXiv summary of Press & Wolf's PTB numbers — used only as a flagged secondary attribution, not as primary evidence.
- Blog posts on weight tying (MartinLwx, Joel Fernandes, datawhale) — useful explanations, redundant with the paper and nanoGPT code; not cited as evidence.
- Several search-indexed numbers (e.g. the KAN-for-small-LMs table) — one data point, not load-bearing.

## 8. Next steps

1. Run the untied baseline and a tied variant on the same seed, report val loss and the parameter table — this is the only missing evidence that gates the top recommendation.
2. Check `torch.backends.cuda.sdp_kernel` / the selected SDPA backend on the actual GTX 1650 (`torch.nn.attention.sdpa_kernel` or a debug print of `_fused_sdp_choice` for a `(32,8,512,16)` fp16 input) to confirm the memory-efficient path is what runs, and benchmark peak memory old vs new.
3. Measure actual token count of `data/data.txt` (one line) so the "observations per vocab entry" statement in the small-vocab write-up can be exact.
4. Only after 1–3: run the RoPE and SwiGLU A/Bs with ≥3 seeds; anything inside noise gets documented as "tested, no effect at this scale" in the README.
