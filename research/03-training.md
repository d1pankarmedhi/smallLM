# Research: Training efficiency and optimization for a tiny from-scratch language model (smallLM, 14.6M params)

Scope: training-loop, data-pipeline, optimizer, schedule, memory and precision choices for `E:/dev/AI/smallLM`
(PyTorch GPT-2 clone, `n_embd=128`, `n_head=8`, `n_layer=8`, `context_size=512`, vocab 50,257, `batch_size=32`,
`max_iters=5000`, `warmup_steps=500`, cosine to `min_lr=5e-4`, AdamW lr 1e-3, betas 0.9/0.95, wd 0.1, eps 1e-9,
grad clip 0.5, eval every 500 steps on the whole val loader). Hardware: GTX 1650 4 GB (Turing, sm_75) or CPU.
Constraint from the repo: educational code that must stay short and readable.

Evidence base: 2024–2026 literature and practice (Muon/Moonlight/Kimi K2, WSD, data-constrained scaling, Liger/Cut
Cross Entropy, Gemma 2 distillation), plus the reference implementations the repo is modelled on (nanoGPT,
modded-nanogpt), plus direct inspection of the smallLM source. Claims from fetched sources are labeled direct
evidence; arithmetic and scale judgements are labeled as researcher inference.

---

## 1. Ground truth: what the code does today (read from repo)

Files inspected: `smalllm/trainer/train.py`, `smalllm/config/config.py`, `smalllm/dataset/text_dataset.py`,
`smalllm/model/lm.py`, `smalllm/model/attention.py`, `README.md`, `smalllm/config/config.py`.

Facts that change the ranking below:

1. **Precision is already correct for this hardware.** `train.py` uses
   `torch.float16 if device == "cuda" else torch.bfloat16` for autocast, with `GradScaler(enabled=device=="cuda")`.
   So the "bf16 vs fp16 on GTX 1650" question is already answered in the right direction; no change needed.
2. **Gradient clipping is applied to *scaled* gradients on CUDA.** `scaler.scale(loss).backward()` is followed by
   `clip_grad_norm_(..., 0.5)` *before* `scaler.step()`; `scaler.unscale_()` is never called. On CUDA this clips in
   `scale`-multiplied space, so the effective threshold is `0.5 / scale` (not 0.5). This is a real bug (details in
   Finding 1). On CPU (`enabled=False`) it is a no-op.
3. **Dataset materializes every sliding window twice** (input + shifted target) as Python lists of tensors with
   `stride=1` (dataset.py). For ~66k tokens that is ~66k × 2 tensors of 512×int64.
4. **The corpus is re-tokenized three times** per run: `create_data_loaders` encodes the whole text, then splits by
   token index, then calls `tokenizer.decode(...)` on each split and `TextDataset` encodes again. Slow at startup and
   conceptually fragile (decode→encode can re-merge BPEs at the split boundary).
5. **Eval is expensive relative to training.** `_evaluate()` runs the *entire* val loader every 500 steps;
   `config.eval_iters` (200) is declared but never used.
6. **No residual scaled init** in `LanguageModel._init_weights` (plain N(0, 0.02) for all Linear/Embedding);
   `lm_head` and `token_embedding_table` are **not tied** (6.43M + 6.43M params; tying would drop the model to ~8.2M).
7. **Attention materializes the full `(B, H, T, T)` score matrix** and its softmax/dropout output in Python
   (`attention.py`), i.e. 8 × 32 × 8 × 512 × 512 values retained for backward.
8. **Dropout 0.1 is on by default**; weight decay is applied to *all* parameters including biases and LayerNorms.
9. `from torch.cuda.amp import GradScaler` is deprecated in recent PyTorch (repo targets 2.7.1); works, emits a warning.

### 1.1 Budget arithmetic (researcher inference; verify with the tokenizer)

- 277 KB of English ≈ **~65–70k GPT-2 BPE tokens** (rule of thumb 4–4.5 chars/token). Measure with
  `tokenizer.encode(data)`.
- **Tokens per step** = 32 × 512 = 16,384. **Total tokens seen** = 5000 × 16,384 = **81.9M**.
- **Passes over the corpus ≈ 1,150–1,250** at ~66k tokens. This is the single most important number in this brief:
  the run is deep in the *data-constrained, many-epoch* regime, not the compute-optimal regime.
- Windows per epoch of the DataLoader ≈ (0.9 × 66k − 512) / 32 ≈ **2,000 steps**, so 5000 steps ≈ 2.5 passes
  through the shuffled window list — while each token has been read ~1,200 times because stride-1 windows overlap.
- **Peak memory at batch 32 (back-of-envelope):**
  - logits `16384 × 50257 × 2 B` (fp16) ≈ **1.65 GB** (and `F.cross_entropy` on fp16 logits may allocate a
    comparable fp32 workspace);
  - attention score/prob tensors `32×8×512×512×2 B × 8 layers` ≈ **1.07 GB** retained for backward;
  - params + Adam moments + grads ≈ 0.25 GB (14.6M × 16 B); MLP/attention activations a few hundred MB.
  - **Total ≈ 3–4.5 GB → batch 32 on a 4 GB card is OOM or within a few hundred MB of it.** This must be measured,
    not assumed (`torch.cuda.max_memory_allocated()` after a few steps).
- **Eval overhead:** val split ≈ 6.6k tokens → ≈ 6,090 windows → ≈ 190 batches per eval × 10 evals = 1,900 forward
  batches ≈ 630 training-step equivalents ≈ **~10–15% of wall-clock** (forward ≈ 1/3 of a training step).
- **Fixed-cost sanity check:** 6 × N × T FLOPs per step ≈ 6 × 14.6M × 16,384 ≈ 1.4 TFLOP/step. A GTX 1650 (TU117,
  2.98 TFLOPS fp32, no tensor cores) puts a step in the ~0.5–1 s range at best → **~5000 steps ≈ 40–90 min GPU**,
  longer on CPU. Any optimization must beat that budget; compile/startup costs of >1 min are 1–3% of the run.

---

## 2. Ranked recommendations (top 8 for the reply)

| # | Change | Verdict | Code cost | Expected effect at this scale |
|---|--------|---------|-----------|-------------------------------|
| 1 | Unscale before `clip_grad_norm_` (fix AMP clipping order) | **Implement now** | 2 lines | Restores intended gradient-spike protection on CUDA; correctness fix |
| 2 | Measure GPU peak; if >~3.5 GB, batch 16 or SDPA attention (logits/attention are the memory hogs) | **Implement/measure now** | 1–5 lines | Makes batch-32 training fit 4 GB; SDPA also saves ~1 GB and some time |
| 3 | Dataset: one token tensor + on-the-fly window slicing (drop list-of-tensors) | **Implement now** | ~15–25 lines, *replaces* code | ~−600 MB Python RAM, seconds instead of tens of seconds startup, removes triple tokenization |
| 4 | Schedule: warmup 500→~100–200, `min_lr` 5e-4→~1e-4 (lr/10), test peak 1e-3 vs 2e-3 | **Implement now** | config only | Likely a visible final-loss improvement (more time at high LR, real cooldown at the end) |
| 5 | Weight-decay parameter groups (no decay on 1-D params: biases, LayerNorm) | **Implement now** | ~5 lines | Small but free regularization/quality gain; standard GPT practice |
| 6 | Trim eval cost (use the unused `eval_iters`, or larger eval batch / fewer evals) | **Implement now** | ~3–5 lines | ~10–15% wall-clock saved |
| 7 | Residual scaled init for residual projections (`std = 0.02/√(2·n_layer)`); optional weight tying | **Implement now / optional** | 3–5 lines | Stability at depth 8; tying removes 6.4M params and usually helps tiny models |
| 8 | `AdamW(fused=True)` guarded by CUDA + signature check | **Implement now (trivial)** | 1–3 lines | ~1–2% end-to-end; free |

Later (opt-in, only if the repo wants depth): `torch.compile` (Windows/Triton caveat), Muon experiment, WSD only
if reusable checkpoints matter, zero-init projections, chunked/fused cross-entropy if batch 32 is kept, distillation
from GPT-2 as an optional bonus.
Skip (no-op or regression at this scale/hardware): muP, MuonClip, activation checkpointing as the first memory fix,
pinned memory/`non_blocking`, DataLoader workers, gradient accumulation, bf16 on the 1650, WSD as a replacement for
cosine at a fixed 5000 steps, dedup/quality filtering/packing (corpus is one book).

---

## 3. Detailed findings

### A. Correctness bugs in the training loop (highest value per line)

#### 1. AMP gradient clipping order — **Verdict: IMPLEMENT NOW**
- **What it is:** With `GradScaler`, gradients after `scale(loss).backward()` are multiplied by the loss scale
  (65536 initially, grows to 2^24). The documented AMP order is `scale(loss).backward()` → `scaler.unscale_(opt)` →
  `clip_grad_norm_` → `scaler.step(opt)` → `scaler.update()`. smallLM clips *before* unscaling.
- **Evidence:** PyTorch AMP examples and the `GradScaler` / `clip_grad_norm_` docs prescribe `unscale_` before
  clipping (PyTorch docs, current; nanoGPT's analogous CUDA path enables fused AdamW and does not clip scaled
  grads). Direct evidence from reading `train.py`: no `unscale_` call.
- **Expected effect at this scale:** Because clipping scales the whole gradient vector *uniformly* when
  `‖S·g‖ > 0.5` (almost always), Adam's normalization mostly cancels it — so training still appears to work — but
  the effective clip threshold is `0.5/S` (≈7.6e-6 at S=65536), i.e. **the intended spike protection at norm 0.5
  never actually engages**, and the effective limit drifts upward as the scaler grows. With `eps=1e-9` this is
  fragile (not a guaranteed visible regression, but wrong and confusing). On CPU (`enabled=False`) the bug is a no-op.
- **Effort:** 2 lines (`self.scaler.unscale_(self.optimizer)` before `clip_grad_norm_`), or switch to
  `torch.amp.GradScaler("cuda", enabled=...)` to silence the deprecation warning.
- **Risk:** Low–medium: genuinely check on CPU and CUDA that the loss curve is unchanged or better. If the author
  *wants* the current behavior's effective "no clipping", say so explicitly instead of relying on the bug.
- **Verdict rationale:** Correctness before speed; 2 lines.

#### 2. Memory budget on the 4 GB GTX 1650: logits and attention, not activations — **Verdict: MEASURE, THEN FIX NOW**
- **What it is:** At batch 32 × context 512 the two large allocations are (a) the LM-head logits
  `B·T·V = 823M` values (1.65 GB in fp16, plus CE workspace) and (b) the manual `(B, H, T, T)` attention
  matrices (~1.07 GB across 8 layers, retained for backward). Either can be cut without touching gradient
  checkpointing: **halve batch to 16** (halves both), or **replace the manual attention with
  `F.scaled_dot_product_attention`** (removes the materialized score/prob matrices from the autograd graph via the
  memory-efficient kernel; 1–3 lines), or **chunk the cross-entropy/head** (Liger-style fused linear cross-entropy).
- **Evidence:** The logits-materialization bottleneck is exactly the motivation of Liger Kernel
  (Hsu et al., 2024, arXiv:2410.10989: "materialization of logit tensors during CE loss computation consumes
  excessive memory… major bottleneck") and Cut Cross Entropy (Wijmans et al., 2024, arXiv:2411.09009). SDPA is
  PyTorch-native (PyTorch SDPA tutorial, PyTorch ≥2.0; dispatches to Flash / memory-efficient / math depending on
  the card's compute capability). Memory arithmetic above is researcher inference — **measure first**.
- **Expected effect at this scale:** If batch 32 currently OOMs or swaps, this is the difference between training
  and not training on the 1650. If it already fits with margin, SDPA may still give a small speed win and ~1 GB
  headroom; lowering batch to 16 does not change 5000-step training quality much (still ~600 passes over the
  corpus) and doubles update count per token if `max_iters` is held fixed.
- **Effort:** batch 16 = config change; SDPA = 3–8 lines in `attention.py` (careful: keep KV-cache path working and
  the causal mask; for `T < S` with cache, `is_causal` does not apply, pass the mask).
- **Risk:** SDPA on sm_75: FlashAttention is Ampere+; the memory-efficient backend is available on sm_50+ in
  PyTorch (verify on the actual card with a one-liner check or `torch.backends.cuda.sdp_kernel` debug output;
  confidence medium, docs do not state the exact sm requirement). Fallback is the math backend = current behavior.
- **Verdict rationale:** Do not add activation checkpointing to solve memory that can be solved for free.

#### 3. Eval overhead — **Verdict: IMPLEMENT NOW**
- **What it is:** `_evaluate()` computes loss over `len(val_loader)` batches (≈190) ten times. `config.eval_iters=200`
  exists but is unused. Either evaluate on the first `eval_iters` batches, raise eval batch size, or evaluate every
  1000 steps instead of 500.
- **Evidence:** Direct code inspection + arithmetic (~10–15% wall-clock, researcher inference). nanoGPT uses
  `eval_iters=200` sampled batches rather than a full pass (nanoGPT `train.py`).
- **Expected effect:** Saves ~10–15% of run time (more on CPU where eval is a bigger share of the step).
- **Effort:** 3–5 lines.
- **Risk:** Low; slightly noisier val loss if a subset is used. With a 6.6k-token val split, all windows overlap
  anyway; a 50-batch subset is fine.
- **Verdict:** Implement now.

### B. Data pipeline

#### 4. Replace list-of-tensors dataset with a single token tensor + on-the-fly slicing — **Verdict: IMPLEMENT NOW**
- **What it is:** Keep `token_ids` as one `torch.Tensor` (dtype `long`, or `int32`/`uint16` on disk). `__getitem__(i)`
  returns `x = tok[i:i+T]`, `y = tok[i+1:i+T+1]` — zero-copy views plus a copy at collate. Drop the decode→re-encode
  round trip; split token ids directly (`train_ids = ids[:split]`, `val_ids = ids[split:]`).
- **Evidence:** nanoGPT's `get_batch` stores tokens in `np.memmap(..., dtype=np.uint16, mode='r')` and slices
  `torch.from_numpy(np.memmap(...)[i:i+block_size].astype(np.int64))` per batch (nanoGPT `train.py`). For a 277 KB
  corpus a memmap is unnecessary — the whole corpus is ~66k tokens (0.5 MB) — but the *pattern* (store once, slice
  per batch) is the same. Direct evidence from `text_dataset.py`: ~2 × 66k tensors × (4 KB + Python overhead) ≈
  **~600 MB** resident memory (inference).
- **Expected effect at this scale:** Startup drops from "tokenize + build 130k tensors + decode/re-tokenize" to one
  encode (~0.2 s); RAM −~600 MB (material on the 4 GB / CPU machine); shuffling a 66k-token tensor instead of a list
  of tensors. Semantics (stride-1 windows, random order) are preserved.
- **Effort:** ~15–25 lines; net code *shorter* than today; delete the tqdm over windows.
- **Risk:** Low. Keep `Tokenizer` wrapper; make sure the val split is by token index before constructing windows.
  Edge case: `(len(ids) - context_size)` must be > 0.
- **Verdict:** Implement now; highest readability+memory win in the data path. Do not bother with `np.memmap`
  itself at 277 KB.

#### 5. DataLoader workers — **Verdict: SKIP**
- **What it is:** `num_workers > 0` for the DataLoader.
- **Evidence:** nanoGPT uses no DataLoader at all; the cost of a worker is process spawn (mandatory on Windows) and
  IPC per batch; here `__getitem__` is a slice of a tensor in RAM (microseconds). PyTorch guidance is that workers
  pay off when per-sample decoding is expensive (images/audio), not for tensor slices. Researcher inference from the
  dataset code.
- **Expected effect:** Zero or negative (Windows spawn overhead, dataset pickling/copying ~MBs) — and it would
  *increase* memory because each worker gets a copy.
- **Effort:** 1 line, risk medium (Windows hangs with `spawn` and unpicklable tokenizer objects).
- **Verdict:** Skip.

#### 6. Data-side work: dedup, quality filtering, packing, multi-epoch — **Verdict: DEDUP/FILTER/PACK = NO-OP; MULTI-EPOCH = ACCEPT AND DESIGN AROUND**
- **What it is:** Corpus is one 277 KB Gutenberg book; tokenization is already a packed contiguous stream.
- **Evidence:** Muennighoff et al., 2023, "Scaling Data-Constrained Language Models" (arXiv:2305.16264): with
  constrained data at fixed compute, **up to 4 epochs of repeated data changes loss negligibly vs unique data**;
  beyond that the value of additional compute/repetition **decays to zero**; they propose a scaling law with
  decreasing value of repeated tokens and excess parameters. Dedup/quality filtering in the literature (e.g., the
  data work behind MiniCPM/Phi-style corpora) targets multi-billion-token web mixes; with one book there is nothing
  to deduplicate and no quality classifier to train.
- **Expected effect at this scale:** None from dedup/filter/pack. The run at 5000 steps × 16,384 tokens is
  ~1,200 epochs (section 1.1), far past the 4-epoch knee: **most of the 5000 steps buy memorization, not
  generalization**. That is a property of the corpus, not of the optimizer. Implications: expect a widening
  train/val gap and a val-loss floor; keep dropout (0.1 is already on), use weight decay properly (Finding 7),
  select the best checkpoint by val loss (already done), and consider that the highest-leverage "optimization" for
  final *loss* is more text, not faster steps. Do not implement stride>1 alone as a "data fix": it changes how many
  distinct windows exist but not how often tokens are seen.
- **Effort:** 0 (no-op) / conceptual.
- **Risk:** Setting expectations; no code risk.
- **Verdict:** No code for dedup/filter/pack; document the multi-epoch regime and maybe lower `max_iters` so
  students don't watch a flat val curve for an hour.

### C. Optimizer and learning-rate schedule

#### 7. Learning-rate schedule: warmup length, min_lr floor, peak LR — **Verdict: IMPLEMENT NOW (config-only)**
- **What it is:** Current: 500/5000 = **10% warmup**, cosine to `min_lr=5e-4` = **50% of peak**. Reference practice:
  nanoGPT's 124M GPT-2 defaults are `learning_rate=6e-4`, `warmup_iters=2000` of `max_iters=600000` (**0.3%**),
  `min_lr=6e-5` (**10% of peak**, "should be ~= learning_rate/10 per Chinchilla"), cosine with linear warmup
  (nanoGPT `train.py`, fetched). Recommended: warmup ~100–200 steps (2–4%), `min_lr≈1e-4` (lr/10) or even lower;
  keep cosine (see Finding 10). Peak LR: 1e-3 is reasonable for a 14.6M model; small models generally tolerate
  higher LR than the 6e-4 used for 124M, so a short sweep over {1e-3, 2e-3, 3e-3} at this size is worth one run —
  that specific claim is **researcher inference**, not sourced.
- **Expected effect at this scale:** (inference, medium confidence) A real final-LR cooldown in the last ~20% of a
  5000-step run typically improves final val loss by a few percent over ending at 5e-4, and a shorter warmup
  recovers ~400 steps of useful high-LR training. With ~1,200 epochs on one book, the cooldown is what turns the
  memorizing trajectory into a better-generalizing final checkpoint; annealing to ≤1e-4 matters more here than at
  Chinchilla scale.
- **Effort:** Config edits only (`warmup_steps`, `min_lr`, `learning_rate`); scheduler code already supports it.
- **Risk:** Low; `SequentialLR` milestone semantics stay correct as long as `warmup_steps < max_iters`. Do not
  shorten warmup below ~100 steps with the fixed init (no QK-norm/zero-init) or early loss spikes may return.
- **Verdict:** Implement now.

#### 8. AdamW betas, eps, and weight-decay parameter groups — **Verdict: PARAM GROUPS IMPLEMENT NOW; BETAS/EPS KEEP**
- **What it is:** Betas (0.9, 0.95) already match GPT-2/GPT-3 and nanoGPT (`beta1=0.9`, `beta2=0.95`). `eps=1e-9`
  vs PyTorch default 1e-8: immaterial at this scale with fp32 params and unscaled grads; keep or set 1e-8, not worth
  a run. The actionable piece: apply weight decay only to parameters with `dim() >= 2` (embedding and matmul
  weights), not to biases/LayerNorm — nanoGPT's `configure_optimizers` does exactly this ("all weight tensors in
  matmuls + embeddings decay; all biases and layernorms don't", `model.py`, fetched), and it uses
  `weight_decay=1e-1` on the decay group.
- **Evidence:** nanoGPT `model.py` (fetched); GPT-2 recipe (Radford et al., 2019) for betas/0.95 and scaled init.
  Decoupled weight decay itself: Loshchilov & Hutter, 2019 (AdamW). No 2024–2026 paper found that overturns
  (0.9, 0.95) at this scale.
- **Expected effect at this scale:** Small but positive: decaying biases/LayerNorm is at best useless and at
  worst shrinks the scales that stabilize a tiny model; in a 1,200-epoch regime weight decay 0.1 on matrices is a
  real regularizer, so getting it onto the right tensors is worth 5 lines. Excluding the 50k embedding table from
  decay is a further variant (not nanoGPT's default) — optional experiment, not a default.
- **Effort:** ~5–10 lines (two param groups in `Trainer.__init__`, plus the fused check from Finding 13).
- **Risk:** Low.
- **Verdict:** Implement param groups now; leave betas/eps alone.

#### 9. WSD (warmup–stable–decay) / trapezoidal schedule vs cosine — **Verdict: SKIP for this fixed-budget run; LATER only if reusable checkpoints matter**
- **What it is:** Warmup → constant LR (stable) → short linear/exponential cooldown to zero at the end; instead of a
  cosine that requires knowing the total budget in advance.
- **Evidence:** Hägele et al., 2024, "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations"
  (arXiv:2405.18392, abstract fetched): constant LR + cooldowns "scales predictably and reliably **similar to
  cosine**", and SWA along the trajectory helps without extra compute. MiniCPM (Hu et al., 2024, arXiv:2404.06395)
  introduces WSD "conducive to continuous training and domain adaptation". Wen et al., 2024/2025,
  "Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective" (arXiv:2410.05192):
  explains why constant-then-decay can branch at any time and match cosine; Schaipp et al., 2025,
  "The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling" (arXiv:2501.18965):
  "the performance of cosine can be matched by an arguably much simpler schedule that combines a constant part with
  a cooldown period in the end"; Luo et al., 2025 (arXiv:2503.12811) provides a multi-power law for constant/cosine/
  step schedules.
- **Expected effect at this scale:** For a *fixed*, pre-declared 5000-step syllabus with no checkpoint-reuse story,
  **WSD ≈ cosine (within noise)** — the entire point of WSD is budget-agnostic continuation, which this repo does
  not need. No expected gain over a well-tuned cosine, and cosine stays the better-teaching schedule (one formula,
  `CosineAnnealingLR` already imported). If the repo later wants "train 5000 steps, then extend to 10000 from a
  stable-phase checkpoint", WSD/trapezoid becomes attractive.
- **Effort:** ~10–15 lines if implemented; more explanation burden in an educational repo.
- **Risk:** Low technically; risk is spending effort on a no-gain change.
- **Verdict:** Skip now; document as the extension path.

#### 10. Muon / MuonClip — **Verdict: Muon = LATER (optional experiment); MuonClip = SKIP (scale-specific)**
- **What it is:** Muon uses momentum followed by Newton–Schulz orthogonalization of the update matrix for hidden
  2-D weights (embeddings/lm_head stay on AdamW); MuonClip (Kimi K2) adds QK-clip weight clipping to prevent
  attention-logit blowups at trillion-parameter scale.
- **Evidence:** modded-nanogpt README (KellerJordan, 2024–2025, fetched): Muon = "Lower memory usage than Adam",
  "~1.5x better sample-efficiency", "<2% wallclock overhead" at the 124M GPT-2/FineWeb speedrun scale; Newton–
  Schulz runs 5 steps with coefficients (3.4445, −4.7750, 2.0315) **in bfloat16**; their optimizer comparison
  (records/track_1_short/2024-10-29) uses `Muon lr=0.02, momentum=0.95`, Adam `lr=0.0018, betas=(0.9,0.95)` for the
  shared embedding/head, with WSD/trapezoid. Moonlight (Liu et al., 2025, arXiv:2502.16982, abstract fetched):
  weight decay + per-parameter update-scale tuning let Muon scale; scaling-law experiments show **~2× compute
  efficiency vs AdamW**; 3B/16B MoE trained on 5.7T tokens. Kimi K2 (Kimi Team, 2025, arXiv:2507.20534, fetched):
  MuonClip = Muon + QK-clip achieves 15.5T tokens with zero loss spikes; explicitly frames Muon's token-efficiency
  advantage as established at large scale.
- **Expected effect at this scale:** Mechanically Muon *works* at width 128 — the matrices are 128×128, 128×512,
  and Newton–Schulz on them is trivial — and the speedrun evidence says sample efficiency gains of ~1.3–1.5× are
  plausible even at small model sizes. But (a) the public evidence is at ~124M params/WebText-scale tokens and at
  3B+, **no evidence found at 14M / width 128**; (b) the gain is in *optimizer steps* (fewer tokens to a target),
  not wall-clock per step, while this run has ~1,200 epochs of a single book — sample-efficiency gains buy little
  when data is the bottleneck and val loss is dominated by memorization; (c) it requires retuning LR to ~0.02–0.05
  and excluding embeddings/head; (d) the reference Newton–Schulz kernel is bf16, which must be cast to fp32 on the
  GTX 1650 (Turing has no bf16) — fine on these tiny matrices, but a silent slow path risk; (e) ~40–60 lines of
  non-obvious code with a 5-term magic-coefficient polynomial is a lot for a "read it in one sitting" repo.
  MuonClip's QK-clip solves instability that appears at thousands of heads/far larger depths; at 8 layers, 8 heads,
  5000 steps there is nothing to clip — adding it is pure complexity.
- **Effort:** Muon ≈ 40–60 lines + config + retune; MuonClip ≈ +20 lines.
- **Risk:** Medium (hyperparameter retune, readibility, bf16 cast on Turing). MuonClip: low effect, medium
  complexity.
- **Verdict:** Leave Muon as a documented "later/optional experiment" (only if the repo wants an optimizer chapter);
  skip MuonClip entirely with the reason above.

#### 11. muP (Maximal Update Parameterization) — **Verdict: SKIP at fixed width**
- **What it is:** A parameterization (init and per-layer LR scaling by width) that makes optimal HPs stable as
  width changes, enabling zero-shot HP transfer from a small proxy to a large model.
- **Evidence:** Yang et al., 2022, "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter
  Transfer" (arXiv:2203.03466, abstract fetched): in muP, "many optimal HPs remain stable even as model size
  changes"; tuning a 13M proxy transferred to beat BERT-large, 40M → 6.7B GPT-3-class. The value is **transfer
  across sizes**, not a lower loss at one fixed size.
- **Expected effect at this scale:** The repo trains one fixed width (128) for 5000 steps and already has a
  working LR. There is no proxy sweep to transfer from, and no bigger sibling model in the repo. Implementing muP
  here would be a complex reparameterization (per-layer LR multipliers, 1/fan_in init scaling, output scaling) that
  buys nothing unless someone wants to train 128 → 256 → 512 widths with one LR. The cheap "muP-like" benefit that
  matters at depth 8 — scaled/zero init on residual projections — is captured separately in Finding 12.
- **Effort:** ~40+ lines and a modelless config mechanism; risk of subtle bugs (per-param LR multipliers interacting
  with cosine scheduler).
- **Risk:** Medium, benefit ~zero at one width.
- **Verdict:** Skip; mention in docs only if scaling to wider configs is planned.

### D. Initialization and architecture (training-relevant)

#### 12. Residual scaled init; zero-init projections; weight tying — **Verdict: SCALED INIT IMPLEMENT NOW; ZERO-INIT LATER; TYING OPTIONAL NOW**
- **What it is:** GPT-2 initializes residual output projections (`c_proj`) with `std = 0.02/√(2·n_layer)` to keep
  the residual stream variance from growing with depth. Zero-init sets residual/output projections to exactly 0 at
  step 0 (a "muP-like" trick in modded-nanogpt, often paired with QK-norm/ReLU²). Weight tying makes `lm_head.weight`
  alias `token_embedding_table.weight`.
- **Evidence:** nanoGPT `model.py` (fetched) applies `normal_(p, std=0.02/sqrt(2*n_layer))` to every parameter
  whose name ends in `c_proj.weight`, "per GPT-2 paper", and sets `wte.weight = lm_head.weight`. modded-nanogpt
  README (fetched) lists "Initialization of projections to zero (muP-like)" among its techniques and a record with
  "zero-init projections, QK-norm"; those results are at 124M/FineWeb speedrun scale, not at 14M.
- **Expected effect at this scale:** Scaled init: modest stability gain at 8 layers (plain 0.02 works, but the
  GPT-2 formula is 3 lines and removes a known depth-dependent variance issue). Zero-init of `out_proj`/`lm_head`:
  probably neutral-to-slightly-positive at depth 8 and 5,000 steps; it changes the early loss curve (needs more
  warmup or a shorter warmup is safer with it) — but there is no evidence at this exact scale, so it is an experiment,
  not a default. Weight tying: reduces params from 14.6M to ~8.2M (saves 6.4M × 16 B ≈ 100 MB of optimizer state),
  halves the embedding-table memory, and is standard for small models; it does not change logits memory. Note tying
  conflicts with zero-initializing `lm_head` — pick one.
- **Effort:** scaled init 3–5 lines; tying 1 line; zero-init 2 lines.
- **Risk:** Low for scaled init and tying (verify tied params are not counted twice by `model.parameters()` — they
  are deduplicated automatically by PyTorch); low–medium for zero-init (check early loss curve).
- **Verdict:** Scaled init now; tying optional now; zero-init later as a documented experiment.

### E. Throughput, memory and hardware-specific items

#### 13. Fused AdamW (`torch.optim.AdamW(fused=True)`) — **Verdict: IMPLEMENT NOW (guarded), small win**
- **What it is:** Single-kernel fused AdamW update; requires CUDA and all params on GPU.
- **Evidence:** PyTorch source `torch/optim/adamw.py` (main, fetched): "With `fused=True`, CUDA supports FP32
  parameters and gradients with BF16 moment buffers" (the model's fp32 params qualify under autocast). nanoGPT
  enables `fused=True` only when `'fused' in inspect.signature(torch.optim.AdamW).parameters` **and** device type
  is CUDA (`model.py`, fetched). That is the standard, safe pattern.
- **Expected effect at this scale:** Optimizer step is a small fraction of a 14.6M-param step whose time is dominated
  by the 16,384×50,257 LM head and cross-entropy; expect ~1–2% end-to-end at most (researcher inference). Zero
  effect on CPU (must be guarded).
- **Effort:** 1–3 lines with the nanoGPT guard (or try/except fallback).
- **Risk:** Low; a `TypeError` on old PyTorch is prevented by the guard. Keep `GradScaler` enabled — params stay
  fp32 so fused + scaler is fine.
- **Verdict:** Implement as a guarded one-liner; do not expect a headline speedup.

#### 14. `torch.compile` during training — **Verdict: LATER (opt-in flag), not a default; benchmark first**
- **What it is:** Wrap the model (or `forward` + loss) in `torch.compile` for Inductor/Triton fusion.
- **Evidence:** Compilation is a one-time cost amortized over many steps; Hugging Face's `torch.compile` guide notes
  compile time matters when a model is compiled once and reused (HF docs, 2024). On Windows GPU, Inductor's default
  backend needs Triton, which **ships no official Windows wheels** — the community `triton-windows` fork
  (triton-lang/triton-windows) is required, with version-matching pitfalls (GitHub issues, 2025–2026; a 2026 blog
  reports `RuntimeError: Cannot find a working triton installation` out of the box and a 24.0 vs 24.0 tok/s result).
  PyTorch 2.7.1 is pinned in this repo, so a Windows+Triton mismatch is a realistic failure mode. On CPU, Inductor
  works without Triton but compile time (tens of seconds) and small-matmul overhead often limit gains for a 14.6M
  model.
- **Expected effect at this scale:** On the GTX 1650 (Turing, no tensor cores), expected training speedup from
  Inductor's fusion of elementwise ops, dropout, softmax and cross-entropy is modest — no benchmark found for this
  exact model/card; typical CPU/GPU PyTorch 2.x training gains are ~10–30% when the graph is fuse-heavy, less when
  large GEMMs dominate (researcher inference, medium–low confidence). Compile time of tens of seconds against a
  ~40–90 min run is ~1–3%, so if the speedup materializes it pays off; if compile fails on Windows it costs a
  confusing error. Note `torch.compile` will not fix the memory peak (logits) unless combined with a fused CE.
- **Effort:** 1 line (`self.model = torch.compile(self.model)`), but + a benchmark protocol (time first 50 steps
  compiled vs eager). Keep the KV-cache generation path out of the compiled module or compile only training forward.
- **Risk:** Medium on Windows/CUDA (Triton install), low on CPU; dynamic shapes not an issue (fixed batch/context;
  batch last may be smaller without `drop_last`, which triggers recompiles — train loader uses `drop_last=True`).
- **Verdict:** Later/opt-in. It is not a regression, just unreliable payoff on this stack; measure before shipping.

#### 15. bf16 vs fp16 on GTX 1650 — **Verdict: NO CHANGE (current code already picks fp16 on CUDA)**
- **What it is:** Mixed-precision dtype selection.
- **Evidence:** GTX 1650 is TU117, compute capability 7.5, and "lacks the RT and Tensor cores" (Tom's Hardware
  review, 2019); BF16 Tensor Cores require compute capability 8.0+ (PyTorch forum thread, 2024: on a T4, also
  sm_75, `torch.autocast(dtype=torch.bfloat16)` raises `RuntimeError: Current CUDA Device does not support
  bfloat16. Please switch dtype to float16.`; the reply states bfloat16 compute is supported on Ampere or newer).
  PyTorch's `torch.cuda.is_bf16_supported()` returns False on compute capability 7.5 (pytorch issue #75427, 2022),
  and nanoGPT selects `bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else float16`
  (`train.py`, fetched). A `source_check` on this claim returned "missing-evidence" due to provider retrieval
  issues; the claim is supported by the directly fetched forum thread, nanoGPT's fallback, and the PyTorch issue.
- **Expected effect at this scale:** Keeping fp16 on the 1650 is correct. Switching to bf16 would either raise the
  automatic error or force slow software emulation (regression). On CPU, bf16 autocast is enabled in the current
  code and works, but on CPUs without AVX512-BF16 it may be no faster than fp32 and can be slightly less accurate;
  leaving it is fine for an educational repo. fp16 on Turing has no tensor-core speedup, but still halves activation
  memory — which matters for Finding 2.
- **Effort:** None (no change). Option: compute `torch.autocast` dtype defensively and only use bf16 where
  `is_bf16_supported()` — already effectively done via device check; leaving as-is is fine.
- **Risk:** None if unchanged.
- **Verdict:** No-op/keep.

#### 16. Pinned memory and `non_blocking` H2D copies — **Verdict: SKIP (negligible at this scale)**
- **What it is:** `xb.pin_memory()` in the DataLoader and `.to(device, non_blocking=True)` to overlap H2D copies.
- **Evidence:** Pinned-memory transfers matter for large host→device payloads; here each batch is
  32 × 512 × 8 B = 128 KB per tensor (256 KB total). At PCIe 3.0 ×16 (~12 GB/s effective) that is ~20 µs of
  transfer against a ~0.5 s step (researcher inference). No 2024–2026 source needed; general PyTorch CUDA
  best-practice guidance applies at much larger transfer volumes.
- **Expected effect:** <0.1% wall-clock; adds `pin_memory=True` (which on Windows can interact badly with
  page-locked memory limits) and extra concepts to an educational loop.
- **Effort:** 2 lines; risk low but real on Windows if pinned memory is exhausted by workers.
- **Verdict:** Skip.

#### 17. Gradient accumulation and effective batch size — **Verdict: SKIP as a throughput tool; note on batch size**
- **What it is:** Splitting batch 32 into micro-batches with `optimizer.step()` every k; effective batch stays 16,384
  tokens/step. Also the question of whether 16,384 tokens/step is the right effective batch at all.
- **Evidence:** With no multi-GPU/DDP and a model that (apart from logits) fits, accumulation buys no throughput —
  it only adds code and a second loop level; if batch 32 OOMs on 4 GB (Finding 2), plain batch 16 is simpler and
  equivalent in memory to accumulation k=2 with micro-batch 16, with no extra code. On effective batch size itself:
  16,384 tokens/step against a ~66k-token corpus means one step is ~0.25 epochs; the run is 1,200 epochs regardless.
  Smaller batches (8–16) give more optimizer updates per fixed `max_iters` and more SGD noise, which can be a mild
  regularizer in the multi-epoch regime, but also make each step less efficient. There is no clean source for an
  optimum at 14M/66k tokens; the honest answer is "1,000+ passes makes batch size a second-order knob; pick what
  fits in memory and tune (peak) LR".
- **Effort:** Accumulation ~5–10 lines if done anyway.
- **Risk:** Accumulation + GradScaler + clipping order interact (scale loss by 1/k, unscale before clip);
  unnecessary complexity for a single-GPU educational repo.
- **Verdict:** Skip accumulation; if memory forces it, use a smaller `batch_size` config, and keep `max_iters`
  fixed (more updates on the same data).

#### 18. Activation checkpointing — **Verdict: SKIP (especially as a memory fix on the 1650)**
- **What it is:** Recomputing layer activations in backward (`torch.utils.checkpoint`) to trade ~20–33% extra
  compute for activation memory.
- **Evidence:** At 8 layers the dominant memory is the logits tensor (1.65 GB fp16) and the `(B,H,T,T)` attention
  matrices (~1.07 GB) — both are *inside* the final head / attention, not the resampled layer activations, which is
  exactly why the memory-efficient literature targets cross-entropy logits first (Liger, arXiv:2410.10989;
  Cut Cross Entropy, arXiv:2411.09009). Checkpointing a 128-wide 8-layer block saves only the few hundred MB of
  MLP/QKV activations, and at 8 layers there is no depth-driven memory pressure in the first place. Direct
  implication (researcher inference): at batch 32/512, checkpointing every block would slow the run ~20–30% while
  leaving the 1.65 GB logits peak untouched — the 4 GB OOM risk would remain.
- **Effort:** ~5–10 lines + `use_reentrant=False` caveats; risk of slowing training noticeably on the 1650.
- **Verdict:** Skip. Use SDPA and/or smaller batch instead (Finding 2).

### F. Distillation and other quality levers

#### 19. Distillation from a larger pretrained GPT-2 — **Verdict: LATER / OPTIONAL; not now**
- **What it is:** Train the 14.6M student against a 124M GPT-2 teacher's next-token distribution (KL/T², same BPE
  vocabulary, so logits align) rather than/in addition to one-hot cross-entropy.
- **Evidence:** Gemma 2 (Gemma Team, 2024, arXiv:2408.00118, abstract fetched): the 2B and 9B models are trained
  "with knowledge distillation instead of next-token prediction" from a larger teacher — direct evidence that KD
  materially improves small-model quality at the low end of the size range. (Older evidence: DistilBERT 2019,
  TinyBERT/MiniLM 2020, all on much larger data.) No evidence found at 14M params / 70k tokens.
  Feasibility here: teacher forward is 124M params (~8.5× student); online KD makes each step ≈ 4–5× slower on
  the 1650. Offline top-k teacher logits for ~66k token positions (k=50 → ~13 MB) is a one-time teacher pass and
  keeps the training loop at student speed — realistic on CPU/GPU, ~60–90 lines plus a cache file.
- **Expected effect at this scale:** Unknown and probably modest-to-moderate. Arguments for: soft targets give
  ~50k-way distributional signal instead of 1-way one-hot, which usually regularizes strongly in low-data regimes.
  Arguments against / risks: (1) the Gutenberg book is very likely in GPT-2's WebText training data, so the teacher
  may be partly reciting memorized text — distillation then transfers *memorization* (and your val split is from
  the same book, so the measured gain is real for this benchmark but leaks if the goal is generalization);
  (2) the repo's identity is "from-scratch" — a teacher dependence changes that; (3) no evidence at this exact
  scale; the best-case gain is a lower loss floor, not speed. If the repo wants a "KD chapter", top-k offline
  labels on a *disjoint* book as a generalization test would be the honest experiment.
- **Effort:** Moderate-high (offline teacher script + cache + KL loss + temperature/alpha hyperparameters);
  readability cost.
- **Risk:** Medium (leakage, teacher-memorization, scope creep).
- **Verdict:** Later/optional; skip for the core training-efficiency pass.

### G. Summary of calibration claims (explicit no-op/regression list)

- **bf16 on GTX 1650:** regression or RuntimeError → keep fp16 (current code correct).
- **MuonClip / QK-clip:** no-op at 8 layers × 8 heads → skip.
- **Activation checkpointing:** no memory relief for the dominant logits/attention peaks; slows the run → skip.
- **Pinned memory / `non_blocking`:** no-op at 128 KB batches → skip.
- **DataLoader workers:** no-op or regression on Windows for tensor slicing → skip.
- **Gradient accumulation:** no throughput benefit on one device; unnecessary code → skip (use batch 16 if OOM).
- **WSD vs cosine at fixed 5000 steps:** within noise of a tuned cosine; its benefit is budget-agnostic reuse →
  skip now.
- **muP at a single width:** its benefit is cross-width transfer; nothing to transfer to → skip.
- **Dedup / quality filters / packing:** no-op for one already-packed book.
- **Fused AdamW, torch.compile:** hardware-gated; fused is a safe guarded 1-liner (~1–2%), compile is a
  Windows/Triton gamble → implement fused now, compile opt-in later.
- **Zero-init projections at 8 layers:** unproven at this scale; experiment only (scaled init is the safe default).
- **Distillation:** changes repo scope, leakage risk, unproven at 14M/70k → later/optional.
- **Multi-epoch repetition:** not a knob to optimize around — ~1,200 passes is 300× past the 4-epoch knee; the real
  lever for val loss is more text or accepting a memorization floor.

---

## 4. Contradictions

- **Muon sample efficiency:** modded-nanogpt reports ~1.5× better sample efficiency at 124M/GPT-2 speedrun scale
  and Moonlight reports ~2× compute efficiency vs AdamW (3B/16B MoE, 5.7T tokens); the optimizer-comparison record
  shows Muon/SOAP/DistributedShampoo all clearly beating Adam on the same benchmark. No source contradicts these,
  but none measures 14M/width-128; extrapolating a 1.5–2× number to this repo is not supported. Recorded as a gap,
  not a contradiction.
- **bf16 on Turing:** PyTorch `torch.cuda.is_bf16_supported()` has an `including_emulation` flag (default True),
  which can make it non-obvious whether "supported" means native or emulated; issue #75427 (2022) reports False on
  compute capability 7.5, while `autocast(bf16)` on a T4 raises a RuntimeError (forum, 2024). Sources agree in
  practice that native bf16 needs ≥8.0; the flag nuance is a corner case. My `source_check` returned
  missing-evidence for the combined claim (provider retrieval limitation); the claim rests on the fetched forum
  thread, PyTorch issue, and nanoGPT's fp16 fallback.
- **SDPA backend on sm_75:** PyTorch's tutorial says availability "depends on compute capability" without listing
  exact numbers; my statement that the memory-efficient kernel works on sm_50+ and Flash requires sm_80+ is from
  general PyTorch knowledge and was not confirmed from the fetched page. Verify on the target card; math fallback
  equals current behavior, so risk is contained.

## 5. Missing evidence

- No benchmark at **14.6M / width 128 / 277 KB / 5000 steps** for: Muon, WSD, torch.compile speedup on GTX 1650,
  fused AdamW share of step time, SDPA speed/memory on sm_75, or baseline step time on the 1650. All scale-specific
  effect sizes are inference and should be measured locally (a 50-step timing + memory probe answers most).
- Exact token count of the corpus, and whether batch 32 actually fits in 4 GB, were not measured here (no execution);
  arithmetic in section 1.1 must be checked with `tokenizer.encode` and `torch.cuda.max_memory_allocated`.
- No source found on knowledge distillation into a ≤20M model on a single ~70k-token book, or on teacher
  contamination for Gutenberg text in GPT-2.
- No source found for "optimal LR at 14.6M width" (the 1e-3 → 2e-3 sweep suggestion is inference from the general
  small-model pattern and nanoGPT's 6e-4 for 124M).
- `source_check` for the bf16/Turing claim returned `missing-evidence` (provider retrieval failed), so that claim is
  validated only by direct reads of the forum thread, PyTorch issue, and nanoGPT code.
- Web search was intermittently rate-limited (Exa 429); several angles (Windows Triton, SDPA arch matrix, WSD
  2025) were resolved via direct fetch of primary pages rather than broad search, so this brief is not an exhaustive
  survey.

## 6. Sources

**Kept (used as evidence):**
- `smalllm/trainer/train.py`, `smalllm/config/config.py`, `smalllm/dataset/text_dataset.py`,
  `smalllm/model/lm.py`, `smalllm/model/attention.py`, `README.md` (local repo, direct inspection) — ground truth
  for every "current behavior" statement and the clip-order bug.
- KellerJordan/modded-nanogpt README (https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/README.md)
  — Muon's ~1.5× sample efficiency, <2% overhead, bf16 Newton–Schulz, zero-init projections.
- modded-nanogpt optimizer comparison record
  (https://raw.githubusercontent.com/KellerJordan/modded-nanogpt/master/records/track_1_short/2024-10-29_Optimizers/README.md)
  — Muon lr=0.02/momentum=0.95, Adam lr=0.0018 for shared embed/head, WSD/trapezoid, optimizer ranking.
- Muon is Scalable for LLM Training (Moonlight), Liu et al., 2025, arXiv:2502.16982 — weight decay + update scale,
  ~2× compute efficiency.
- Kimi K2: Open Agentic Intelligence, Kimi Team, 2025, arXiv:2507.20534 — MuonClip/QK-clip, zero loss spikes over
  15.5T tokens.
- Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations, Hägele et al., 2024, arXiv:2405.18392 —
  constant LR + cooldown scales like cosine; SWA.
- Understanding Warmup-Stable-Decay Learning Rates, Wen et al., 2024/2025, arXiv:2410.05192 — WSD river-valley view.
- The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling, Schaipp et al., 2025,
  arXiv:2501.18965 — cosine matched by constant + cooldown.
- A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules, Luo et al., 2025, arXiv:2503.12811.
- MiniCPM, Hu et al., 2024, arXiv:2404.06395 — WSD for continuous training/domain adaptation.
- Tensor Programs V (muP), Yang et al., 2022, arXiv:2203.03466 — HP stability across width; transfer from 13M/40M
  proxies.
- nanoGPT `train.py` and `model.py` (https://raw.githubusercontent.com/karpathy/nanoGPT/master/train.py,
  https://raw.githubusercontent.com/karpathy/nanoGPT/master/model.py) — memmap uint16 batches, no DataLoader,
  lr 6e-4 / min_lr 6e-5 / warmup 2000/600000, betas 0.9/0.95, wd 0.1, param-group rule, scaled `c_proj` init,
  weight tying, guarded fused AdamW, fp16 fallback.
- Scaling Data-Constrained Language Models, Muennighoff et al., 2023, arXiv:2305.16264 — ≤4 epochs ≈ unique data,
  repetition value decays to zero.
- Gemma 2, Gemma Team, 2024, arXiv:2408.00118 — 2B/9B trained with distillation from a larger teacher.
- Liger Kernel, Hsu et al., 2024, arXiv:2410.10989 — logits materialization as CE memory bottleneck; chunked FLCE.
- Cut Your Losses in Large-Vocabulary Language Models, Wijmans et al., 2024, arXiv:2411.09009 — chunked
  cross-entropy memory reduction.
- PyTorch source `torch/optim/adamw.py` (main)
  (https://raw.githubusercontent.com/pytorch/pytorch/main/torch/optim/adamw.py) — fused=True CUDA FP32 params/BF16
  moment buffers.
- PyTorch forum: "Current CUDA Device does not support bfloat16. Please switch dtype to float16" (2024)
  (https://discuss.pytorch.org/t/current-cuda-device-does-not-support-bfloat16-please-switch-dtype-to-float16/201564)
  — autocast(bf16) RuntimeError on T4 (sm_75); bf16 needs ≥8.0.
- pytorch/pytorch issue #75427 (2022) — `is_bf16_supported()` False on cc 7.5 (T1200).
- torch.cuda.is_bf16_supported docs (https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.md).
- Tom's Hardware GTX 1650 review, 2019
  (https://www.tomshardware.com/reviews/geforce-gtx-1650-turing-gpu,6096.html) — TU117 lacks RT and Tensor cores.
- triton-lang/triton-windows (https://github.com/triton-lang/triton-windows) and "torch.compile on Windows GPU"
  (2026, https://b1ackjack12.github.io/posts/torch-compile-on-windows/) — no official Triton Windows wheels,
  `Cannot find a working triton installation`; HF torch.compile guide
  (https://huggingface.co/docs/transformers/v4.46.2/en/perf_torch_compile) — compile time amortization.
- PyTorch SDPA tutorial (https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)
  — backend dispatch depends on compute capability.
- vLLM sm_75 throughput analysis repo (https://github.com/LUOaini1213/vllm-sm75-throughput) — fp16 small-GEMM
  behavior on GTX 1650 (context for precision expectations; inference workload).

**Rejected/deprioritized:**
- Kimi K2 tech report PDF raw mirror — duplicate of arXiv HTML; used only for the MuonClip sentence.
- Speculative 2026 "Spectral Allocation: Why Muon Outperforms Adam" (arXiv:2608.25990) — not needed; Muon verdict
  already conservative.
- "Speedrun Optimization Writeup" discussion #211 and PR #146 — redundant with the README and optimizer record.
- Assorted torch.compile benchmark repos on RTX 3090/4090/A100 — wrong hardware class (not sm_75, not 14M).
- Generic Apex/YOLOv5 AMP threads — anecdotal, older; the PyTorch forum T4 thread and nanoGPT fallback are stronger
  and same-era enough for a 2019-architecture fact.

## 7. Next steps

1. Read the actual numbers off the target machine: corpus token count, 20-step timing, `torch.cuda.max_memory_allocated()`
   for batch 32 vs 16 (answers Findings 2, 13, 14 with local evidence).
2. Land the five zero-risk items in one PR: clip/unscale order, dataset token-tensor slicing, LR schedule config
   (warmup 100–200, min_lr 1e-4, peak sweep), weight-decay param groups, eval trim (+ guarded fused AdamW,
   scaled init). Keep each as a separate small commit with a before/after val-loss log.
3. Only then consider the optional experiments: Muon on hidden matrices (fp32 Newton–Schulz on Turing), SDPA/chunked
   CE if batch 32 is kept, zero-init projections, and offline top-k distillation from GPT-2 on a disjoint book.

---

```acceptance-report
{
  "criteriaSatisfied": [
    {
      "id": "criterion-1",
      "status": "satisfied",
      "evidence": "Wrote the full markdown research brief (19 ranked findings with what/evidence/year/link/effect/effort/risk/verdict, explicit no-op and regression list for non-bf16 and 5000-step constraints, local code receipts, contradictions, missing evidence, sources, next steps) to the authoritative output path; reply carries the compact top-8 ranked summary."
    }
  ],
  "changedFiles": [
    "C:\\Users\\User\\.pi\\agent\\sessions\\--E--dev-AI--\\subagent-artifacts\\outputs\\b36fdabc-e542-44cb-95da-cf67dd97e87d\\task-3.md"
  ],
  "testsAddedOrUpdated": [],
  "commandsRun": [],
  "validationOutput": [
    "No files in the repo were modified; no tests or commands were run (research-only task).",
    "Evidence validated by direct fetch of primary sources: nanoGPT train.py/model.py, modded-nanogpt README and optimizer record, PyTorch adamw.py source, PyTorch forum T4 bf16 thread, arXiv abstracts (2405.18392, 2410.05192, 2501.18965, 2502.16982, 2507.20534, 2305.16264, 2408.00118, 2410.10989, 2411.09009, 2203.03466, 2404.06395).",
    "source_check on the bf16/Turing claim returned status missing-evidence (provider retrieval limitation); claim instead supported by fetched forum thread, PyTorch issue #75427, and nanoGPT fp16 fallback, and disclosed as such in the brief.",
    "Web search provider (Exa free MCP) intermittently rate-limited; unaffected angles were covered via direct page fetches."
  ],
  "residualRisks": [
    "No code was executed: token-count estimate (~66k), 4GB peak-memory arithmetic (~3-4.5GB at batch 32), and eval-overhead estimate (~10-15%) are back-of-envelope and must be measured on the GTX 1650.",
    "Muon, WSD, torch.compile, SDPA-on-sm_75 and fused-AdamW effect sizes at 14.6M/width-128 are inferences from larger-scale evidence; no source measures this exact configuration.",
    "SDPA backend availability on sm_75 (mem_efficient sm_50+ vs Flash sm_80+) was not confirmed from a fetched page; the brief marks it medium confidence and requires a runtime check.",
    "Distillation evidence (Gemma 2, 2024) comes from 2B/9B models, not 14M/70k tokens; leakage of the Gutenberg book in GPT-2's training data is an unverified risk.",
    "Pre-existing correctness issues not fixed here (no edits were permitted by this task): the scaled-gradient clipping order in train.py and unused eval_iters are described with suggested fixes in the brief."
  ],
  "noStagedFiles": true,
  "diffSummary": "Added research brief markdown at the authoritative artifact output path; no repository files were changed.",
  "reviewFindings": [
    "no blockers (research brief is documentation only; the code-level recommendations in it are evidence-backed but untested on the target hardware)"
  ],
  "manualNotes": "Task instructions named E:/dev/AI/smallLM/research/03-training.md, but the run's output override states the C:\\Users\\User\\.pi\\agent\\sessions\\...\\task-3.md path is authoritative and to ignore other paths, so the brief was written there; the parent may copy it to the repo's research/ directory. Key local-code discovery worth surfacing: smallLM already uses fp16 (not bf16) on CUDA, and train.py clips gradients before GradScaler.unscale_(), making the time-based clipping effectively a uniform rescale on CUDA (fix: call scaler.unscale_(optimizer) before clip_grad_norm_)."
}
```
