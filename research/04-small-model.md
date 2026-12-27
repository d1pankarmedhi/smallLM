# Research: What Actually Moves the Needle for Sub-100M Parameter Language Models (2024–2026)

**Target:** `E:/dev/AI/smallLM` — from-scratch GPT-2 clone, 14.6M params, 8 layers × 128 dims, GPT-2 BPE (50,257 tokens), trained on one 277,308-character Gutenberg ebook, evaluated only by cross-entropy loss and manual sample reading.

**Research question:** which published practices for tiny LMs are worth adopting here, what is a realistic honest baseline, and what should be skipped because it only pays off at larger token budgets.

---

## Summary

For a 14.6M model on 277KB of text, the bottleneck is **data and measurement, not architecture**. The single most valuable change is a **held-out bits-per-byte (BPB) baseline plus fixed-seed generation checks**, because every other change is unmeasurable without it. The highest-leverage model changes are **weight tying** (frees 6.43M of 14.6M params — 44% — in one line) and a **smaller vocabulary** (50k BPE embeddings+head are 12.9M of 14.6M params, 89%), both of which address the same pathology: at this size "most of the model is vocabulary, not computation." The largest *quality* lever is **more and cleaner in-domain text**, consistent with the small-model literature that data quality dominates quantity at this scale. Distillation from off-the-shelf GPT-2 logits, multi-token prediction, curriculum learning, and multi-stage data mixing are all **skip/later** items: the evidence for them is at 100M+ params and/or billions of tokens, and the one directly relevant 2026 study found off-the-shelf GPT-2 distillation *hurt* 7M–19M students on TinyStories.

**Honest baseline estimate (researcher inference, must be measured):** with the current recipe on the last 10% of the same book, expect roughly **1.6–2.2 BPB** (validation loss ≈ 4.5–6.0 nats/token, assuming ~4.0 bytes/token). A uniform-guessing model scores **~3.9 BPB**. Treat these as priors to sanity-check the first measurement, not as results.

---

## 0. The target repo's actual budget (why the ranking looks like this)

From `README.md` and the code:

| Component | Params | Share |
|---|---:|---:|
| Token embedding (50,257 × 128) | 6,432,896 | 44.2% |
| Output head (128 × 50,257 + bias) | 6,483,153 | 44.5% |
| Position embedding (512 × 128) | 65,536 | 0.4% |
| 8 transformer blocks (197,888 each) | 1,583,104 | 10.9% |
| Final LayerNorm | 256 | — |
| **Total** | **14,564,945** | 100% |

- **89% of parameters are the vocabulary tables**, and they are untied.
- The corpus is 277,308 characters. At ~4.0 bytes/token for GPT-2 BPE on English prose that is **~65–80k tokens** (inference from the character count; measure the exact number). Training runs 5,000 × 32 × 512 = **82M tokens**, i.e. roughly **1,000+ epochs** over the training split. The model is massively overfit-prone and data-starved, not parameter-starved.
- `val_split=0.1` already exists in `main.py`, so a held-out set is available; what is missing is a normalized metric (BPB), a fixed generation protocol, and a bug-free split (the README already notes the encode→decode→re-encode round trip at the split).
- The repo uses `stride=1`, so validation windows overlap by 511 tokens. That is fine for a stable loss estimate but means the effective validation sample is far smaller than the window count suggests; report BPB over contiguous non-overlapping chunks as well.

---

## 1. Evaluation: bits-per-byte + held-out loss + generation checks

**What it is.** Replace/augment raw cross-entropy in nats with **bits-per-byte**, which normalizes loss by tokenizer compression so numbers are comparable across tokenizers and corpora:

```
BPB = (CE_loss_nats / ln 2) / bytes_per_token
bytes_per_token = total_bytes / total_tokens
```

`nanochat` uses exactly this as its primary training metric (`val_bpb`), calling it "validation loss in vocab-size-invariant units of bits per byte" ([karpathy/nanochat README, 2025–2026](https://github.com/karpathy/nanochat)). The formula and its motivation are standard in byte-vs-token comparisons ([Pagnoni et al., Byte Latent Transformer, 2024](https://arxiv.org/abs/2412.09871)). The tokenizer-dependence of raw perplexity is also stated directly in [Super Tiny Language Models, 2024](https://arxiv.org/abs/2405.14159).

**Evidence.**
- nanochat tracks `val_bpb` alongside a downstream CORE score and samples; it treats BPB as the first thing to watch when changing code ([nanochat](https://github.com/karpathy/nanochat)).
- TinyStories evaluated tiny models with both loss curves and a fixed GPT-4-judged generation protocol (~50 prompts, 10 completions each at temperature 1) because loss alone did not capture fluency ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)).
- BabyLM's evaluation suite (BLiMP, BLiMP Supplement, EWoK/GLUE) is built for 100M-word-budget models and shows most submissions near 50% chance on the hidden EWoK task ([Hu et al., 2024](https://arxiv.org/abs/2412.05149)) — a useful warning that even dedicated small-model benchmarks are near-noise at the low end. MMLU-style benchmarks are meaningless for a single-book 14.6M model.

**Expected effect at 14.6M / 277KB.** Zero direct quality change; it is the instrument that makes every other change testable. It will also immediately reveal the overfitting gap between train and val loss. Expect a large train/val gap at 1,000+ epochs.

**Effort.** Low: one small `evaluate.py` (~80–120 lines) that (a) computes train/val BPB on non-overlapping chunks, (b) prints the uniform baseline `ln(vocab)/ln2 / bytes_per_token`, (c) generates from 5–10 fixed prompts with fixed seeds at two temperatures and writes the samples to a markdown file. No new dependencies. Optionally fix the split round-trip noted in README "Known issues" #1.

**Verdict: IMPLEMENT NOW (rank #1).** Nothing else is defensible without it.

---

## 2. Data quality, quantity, and curation at tiny scale

**What it is.** At sub-100M scale, the training corpus is the dominant variable: deduplication, filtering for quality, and matching the distribution you want to generate. Synthetic narrow corpora (TinyStories) are the extreme version; textbook-style filtering (Phi) is the large-scale version.

**Evidence.**
- **TinyStories (2023)** trained models from ~1M to ~35M params (and a ~80M run) on synthetic stories using a ~1,500-word vocabulary; a 2.5M model produced continuations judged higher quality than GPT-2 XL (1.5B), and 33M/8-layer models answered most prompts correctly ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)). Key detail for this repo: they kept only the **top 10K tokens** of the tokenizer and used window 256 / context 512, and found coherence improves with hidden size 64→128.
- **Data quality vs quantity (2024/2025):** on TinyStories, "training data quality plays a more significant role than quantity"; 25% duplication gave +0.87% accuracy without much perplexity change, while 100% duplication caused a −40% accuracy collapse ([Sajith & Kathala, 2024](https://arxiv.org/abs/2411.15821)). Caveat: accuracy on TinyStories-style tasks, small-scale study.
- **SmolLM2 (2025):** the 135M model was trained on **2 trillion tokens** and, notably, "benefited from a single-stage training approach with consistently high-quality data," unlike the 1.7B four-stage recipe; filtering DCLM with the FineWeb-Edu classifier and dropping score-0 samples was part of the winning mixture ([Allal et al., 2025](https://arxiv.org/abs/2502.02737)). The *principle* (consistent high quality, no fancy staging at small size) transfers; the *token count* does not.
- **Phi-1 (2023):** 1.3B params on ~7B tokens of "textbook-quality" and synthetic data reached 50.6% HumanEval ([Gunasekar et al., 2023](https://arxiv.org/abs/2306.11644)). The curation principle transfers; generating synthetic textbooks for 277KB of Gutenberg prose does not pay for itself.
- **BabyLM 2024:** the data-constrained challenge (100M / 10M words) explicitly motivated allowing participants to bring curated data because "pretraining data quality has been linked to large improvement gains" ([Hu et al., 2024](https://arxiv.org/abs/2412.05149)).

**Expected effect at 14.6M / 277KB.** This is the biggest real lever. The model sees ~70k tokens vs 14.6M params (≈0.005 tokens/param; Chinchilla-style compute-optimal is ~20 tokens/param). Adding 5–10× more **same-domain, deduplicated** text and holding out a fixed validation slice should substantially reduce the train/val gap and lower held-out BPB — **inference: roughly 0.2–0.6 BPB improvement** if the corpus stays stylistically consistent; low-medium confidence, highly dependent on how the validation set is defined. Deduplicating the existing 277KB is cheap but likely a small win because a single Gutenberg ebook is already near-duplicate-free.

**Effort.** Low for dedup/cleaning and a small multi-file corpus loader; medium if pulling and cleaning more Gutenberg books or a TinyStories subset. Keep the pipeline a single readable script.

**Verdict: IMPLEMENT NOW for the data-loading/cleaning path and for adding a handful of same-author/same-genre books (rank #2).** Skip Phi-style synthetic textbook generation. Consider TinyStories-style synthetic data only as an explicitly separate dataset (see §10).

---

## 3. Weight tying (input embedding = output head)

**What it is.** Share one parameter matrix between `token_embedding_table` and the LM head instead of two separate tables.

**Evidence.**
- Original result: tying the output and input embeddings improves language models and reduces parameters ([Press & Wolf, 2017](https://aclanthology.org/E17-2025/)); a 2024 theoretical/empirical follow-up ties the practice to the distributional hypothesis and finds tied models obtain better perplexity and word-similarity scores while using fewer parameters ([Bertolotti & Cazzola, 2024](https://proceedings.mlr.press/v235/bertolotti24a.html)).
- **MobileLLM (2024):** at 125M, sharing embeddings reduced parameters by 16M (~11.8%) for a **0.2-point** average accuracy drop; spending the saved budget on depth (32 layers) recovered +0.4 points while still using 10M fewer parameters than a 135M baseline. At 125M with vocab 32k, the two embedding tables were >20% of the model ([Liu et al., 2024](https://arxiv.org/abs/2402.14905)).
- **Contradiction — SLLama (2025):** under a strict 10M-token budget, argues embedding tying "significantly diminishes linguistic competence in compact models"; reports a tied 2.4M model at 56.0% BLiMP vs an untied 4.4M model at 91.9% ([SLLama, 2025](https://aclanthology.org/2025.emnlp-main.1198.pdf)). This comparison is **not size-controlled** (tied model is 2.4M vs untied 4.4M and includes other architecture changes), so it is evidence that capacity loss can dominate, not that tying per se is harmful.

**Expected effect at 14.6M / 277KB.** Saves **6,432,896 parameters (44.2% of the model)** and removes the output bias vector (50,257 params). At fixed budget you can roughly quadruple the block stack (8 → ~30 layers at d=128) or widen. Quality at fixed budget: **neutral-to-slightly-better BPB** is the honest expectation; the more certain effect is "same quality, ~8.1M params" or "better quality at 14.6M after reallocating capacity." Tying also helps rare tokens because the output gradient flows into the input table. For a 277KB corpus with a 50k vocab, many tokens occur only a handful of times, so this is a real benefit. **Inference; medium confidence.**

**Effort.** Very low: remove the head bias, set `self.lm_head.weight = self.token_embedding_table.weight`, adjust parameter count in README. Then optionally retune `n_layer`/`n_embd`.

**Verdict: IMPLEMENT NOW (rank #3).** Best effort-to-value ratio in the repo.

---

## 4. Tokenizer vocabulary size: 50k GPT-2 BPE vs a small vocab

**What it is.** Train a BPE tokenizer on the corpus with 4k–16k merges (or use byte-level/char-level), instead of reusing GPT-2's 50,257-token table.

**Evidence.**
- **Parameter share:** at 14.6M the embedding + head is 89% of params. The Super Tiny Language Models paper puts embedding+head at 45–62% of a GPT-2-sized model depending on tying, and proposes byte-level tokenization with pooling that cuts parameters 90–95% ([Hillier et al., 2024](https://arxiv.org/abs/2405.14159)). At 14.6M the share is even more extreme.
- **TinyStories** used only the **top 10K** GPT-Neo tokens and still produced coherent English at 1M–33M params ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)).
- **GPT-wee** trained 0.42M/1.55M/7.52M models with 4k/8k/16k BPE vocabularies under BabyLM-style constraints ([GPT-wee, 2023](https://aclanthology.org/2023.conll-babylm.2.pdf)).
- **Counter-evidence at larger scale:** "Tokenizer Choice for LLM Training: Negligible or Crucial?" found 33k/50k vocabularies best in monolingual English ([2024](https://arxiv.org/abs/2310.08754)); "Large Vocabulary Size Improves Large Language Models" ([2025](https://aclanthology.org/2025.findings-acl.57.pdf)); PanGu-π Pro notes that in *tiny* models an oversized vocabulary can consume a large fraction of parameters and uses a compact tokenizer ([2024](https://arxiv.org/abs/2402.02791)); vocabulary reduction for small LMs loses some performance, much recoverable by fine-tuning ([Nozaki et al., COLING 2025](https://aclanthology.org/2025.coling-industry.64/)).

**Expected effect at 14.6M / 277KB.**
- 50k → 8k with tying: embedding drops 6.43M → 1.02M; model drops 14.6M → ~2.6M before reallocating. Keeping 14.6M buys ~30+ layers or d=256.
- Sequence length inflates ~1.3–1.8× for the same text, so a 512-token context covers ~35–45% less text, and a fixed `max_new_tokens` covers less too. More tokens per character means more optimizer updates per pass over the book and denser learning signal for rare words — generally good at this data scale. But the model's long-range window shrinks unless `context_size` is raised.
- Because BPB is tokenizer-invariant, you can compare tokenizers directly once §1 exists. Expect **moderately better BPB per training step and much smaller/cheaper model**; medium confidence. Risk: worse worst-case tokenization of unusual words (Gutenberg prose is standard English, so low risk).
- A **byte-level or char-level** model is the cleanest educational option (no tokenizer dependency, vocab 256, ~88% fewer embedding params) but sequences become 4× longer, so 512 context covers ~512 characters; TinyStories' small models worked at character/byte scale, but for a full ebook this is a bigger change.

**Effort.** Medium: train a small BPE tokenizer (e.g. `tokenizers` or a ~100-line BPE trainer), save it, swap the tokenizer wrapper, retune `context_size`/`max_iters`, and re-baseline. Retraining the model is required.

**Verdict: IMPLEMENT NOW / NEXT (rank #4).** It directly attacks the 89%-of-parameters problem. Do it only after §1 so the BPB comparison is honest. A byte-level variant is the most explainable long-term option for an educational repo.

---

## 5. Architecture: deep-and-thin, SwiGLU/GQA/RoPE, width vs depth

**What it is.** Reallocate capacity: more layers at smaller width ("deep and thin"), modern blocks (SwiGLU, grouped-query attention, rotary positions, RMSNorm).

**Evidence.**
- **MobileLLM (2024)** trained 19 models at ~125M and ~350M: at ~125M, "30 or even 42 layers perform significantly better than those with 12 layers"; optimal depth ~30 for sub-billion models; depth increase gave +0.9%/+1.1%; SwiGLU +1.3%; GQA (16→4 KV heads) comparable at 125M for ~10% size reduction; embedding sharing +2.7%/4.3% overall gains ([Liu et al., 2024](https://arxiv.org/abs/2402.14905)).
- **TinyStories (2023):** depth mattered for reasoning/instruction following (1 layer struggled, 2 layers gave some instruction following), while consistency emerged with hidden size 64→128; a 21M/1-layer model still produced a consistent completion ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)).
- **nanochat** treats **depth as the single complexity dial** and derives width/heads/LR from it, which is a clean pattern for an educational repo ([nanochat](https://github.com/karpathy/nanochat)).

**Expected effect at 14.6M / 277KB.** Small-to-moderate. MobileLLM's +0.9–1.1% is at 125M with hundreds of billions of tokens; at 14.6M on 277KB the data bottleneck dominates, so expect **a small BPB change (inference: <0.1 BPB)**, possibly negative if depth is added without enough data. Deep-thin plus weight tying is a coherent package: after §3 you can go 8 → ~30 layers at d=128 within the same budget. SwiGLU/GQA/RoPE are modest, explainable wins and worth doing only with §1 in place.

**Effort.** Low for layer/width retuning (Config fields); medium for SwiGLU/RoPE/GQA (touches `mlp.py`, `attention.py`). Keep one change per commit so the eval harness can attribute the effect.

**Verdict: LATER, after §1–§4 (rank #5).** Not the first thing; do the free/cheap reallocation (tying → depth) first.

---

## 6. Distillation from GPT-2 logits

**What it is.** Train the tiny student on a soft target (KL to a teacher's logits) in addition to hard next-token labels.

**Evidence.**
- **Positive at small scale, but with an in-domain teacher:** BabyLlama-2 distills two teachers into a **345M** student on 10M words and beats both its teachers and 100M-word baselines on BLiMP/SuperGLUE ([Tastet & Timiryasov, 2024](https://arxiv.org/abs/2409.17312)). BabyLM submissions with self-trained teachers also report gains ([Teaching Tiny Minds, 2024](https://aclanthology.org/2024.conll-babylm.27.pdf)).
- **Directly negative with an off-the-shelf teacher:** a 2026 TinyStories study distilled GPT-2 (124M) and GPT-Neo-125M into students of **7.24M, 8.26M, 9.3M, 12.34M and 19.22M** params. Every size got **worse** validation cross-entropy; harm grew monotonically with teacher weight (e.g. 12.34M student: baseline 4.992 → distilled 5.356 at α=0.5; 19.22M: 4.469 → 4.740). Distillation also took ~3–4× longer. The authors attribute the harm mainly to domain mismatch; moving to WikiText-2 roughly halved the harm but it stayed negative ([Weldeananiya, 2026](https://zenodo.org/records/24567324/files/weldeananiya-2026-offtheshelf-teacher-distillation-tinystories.pdf)). Caveat: pre-print with a corrected metric bug and single-seed parts.

**Expected effect at 14.6M / 277KB.** Likely **neutral-to-negative**. GPT-2's web-domain distribution is a poor match for one Gutenberg book, and this is the exact regime (7–19M students, small data) where off-the-shelf distillation measured harmful. A teacher trained from scratch on the same 277KB would just be a bigger version of the same model — mostly self-distillation, unlikely to be worth the complexity.

**Effort.** Medium (teacher forward passes, temperature/α, loss change, longer training).

**Verdict: SKIP.** Flag: only revisit if you first train an in-domain teacher *and* have >10M tokens (BabyLlama-2's regime).

---

## 7. Multi-token prediction (MTP)

**What it is.** Add extra heads that predict tokens t+2, t+3, … at each position, instead of only t+1.

**Evidence.**
- **Meta (2024):** MTP improves large models; results are data- and scale-dependent ([Gloeckle et al., 2024](https://proceedings.mlr.press/v235/gloeckle24a.html)).
- **BabyLM 2025:** a 130M GPT-2 trained for 10 epochs on the 10M-word Strict-Small corpus benefits from MTP, and gains hold under severe data constraints; a curriculum (NTP first, then add the second token) helps ([Aynetdinov & Akbik, 2025](https://aclanthology.org/2025.babylm-main.41/); [Pre-Training Curriculum for MTP, 2025](https://arxiv.org/html/2505.22757)).

**Expected effect at 14.6M / 277KB.** Unknown and probably small or negative: the positive evidence is at 130M/10M words, 14× the params and ~140× the tokens of this repo. Adds heads, a loss weighting, and possibly a curriculum — a lot of code for an educational repo, and it complicates generation. **Inference: skip.**

**Effort.** Medium-high (extra heads, loss, schedule, generation changes).

**Verdict: SKIP (or later only if the repo grows to a multi-million-token corpus).**

---

## 8. Curriculum learning and sequence-length schedules

**What it is.** Order training data by difficulty or length: short sequences first, or easy→hard examples.

**Evidence.**
- **BabyLM 2024:** cognitively plausible curriculum learning "has not led to considerable improvements over non-curriculum models" ([Salhan et al., 2024](https://aclanthology.org/2024.conll-babylm.15/)).
- **Variable sequence-length curriculum (NeurIPS 2024):** helps throughput and stability at scale by bucketing short sequences, motivated by long-sequence compute cost ([Pouransari et al., 2024](https://arxiv.org/abs/2405.13226)).
- **SmolLM2 (2025):** the 135M model preferred a **single-stage** high-quality-data recipe over multi-stage mixing ([Allal et al., 2025](https://arxiv.org/abs/2502.02737)).

**Expected effect at 14.6M / 277KB.** Negligible. A 277KB single book has no long-document length structure to exploit, and one epoch sees only ~70k tokens, so ordering matters rarely. **Inference.**

**Effort.** Medium (sampler changes).

**Verdict: SKIP.** Flag: sequence-length curricula pay off with long documents and large token budgets, not here.

---

## 9. Optimizer and schedule tweaks (WSD, Muon)

**What it is.** Alternative LR schedules (warmup-stable-decay) and optimizers (Muon for 2D weight matrices).

**Evidence.**
- **SmolLM2 135M** used a WSD scheduler at lr 3e-3 with a cooldown phase and GQA ([Allal et al., 2025](https://arxiv.org/abs/2502.02737); [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)).
- **nanochat** uses AdamW + Muon to reach GPT-2 capability cheaply, and the speedrun leaderboard attributes large wall-clock gains to stack-wide improvements ([nanochat](https://github.com/karpathy/nanochat)).

**Expected effect at 14.6M / 277KB.** Small. At 1,000+ epochs on a single book, the schedule matters far less than regularization/data (the model is fitting a fixed small distribution). WSD is a low-risk test with §1 in place. Muon is an interesting educational addition but orthogonal to the core problem.

**Effort.** Low for WSD (swap scheduler in `train.py`); medium for Muon (new optimizer, extra code).

**Verdict: LATER (rank #8).** Do WSD only if the BPB curve shows the current cosine schedule is leaving loss on the table. Skip Muon for now.

---

## 10. Synthetic data / TinyStories-style corpus (optional dataset)

**What it is.** Use a narrow, synthetic, low-vocabulary corpus (TinyStories or a generated equivalent) instead of literary Gutenberg prose.

**Evidence.** TinyStories is the strongest existence proof that <10M-param models can produce fluent, grammatical, coherent multi-paragraph text when the data distribution is narrow enough, with 2.5M models beating GPT-2 XL on story continuations ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)). BabyLM 2024 also investigated synthetic story data as a method ([Theodoropoulos et al., 2024](https://aclanthology.org/2024.conll-babylm.28/)).

**Expected effect at 14.6M / 277KB.** Very large *if the goal is fluent generated English*: this is the best-documented path from "babble" to "coherent stories" for tiny models. But it changes the repo's premise (one real book) and requires a ready-made corpus, not generation code. **Inference: high impact, low certainty for this specific repo's goals.**

**Effort.** Low if downloading an existing TinyStories subset and pointing `train_data_path` at it; high if generating your own.

**Verdict: LATER / OPTIONAL (rank #7).** Offer it as a second dataset and compare BPB (note: out-of-domain comparisons are not meaningful — only compare within the same corpus).

---

## 11. End-of-text stopping and generation hygiene

**What it is.** Stop generation at `<|endoftext|>`, and treat document boundaries as real.

**Evidence.** The repo's README lists "Generation never stops at the end-of-text token" as a known issue; neither `generate()` nor the CLI checks for it. nanochat and nanoGPT both sample with a fixed seed for reproducible comparisons ([nanochat](https://github.com/karpathy/nanochat)). TinyStories' generation protocol used fixed prompts, fixed temperature, multiple samples ([Eldan & Li, 2023](https://arxiv.org/abs/2305.07759)).

**Expected effect at 14.6M / 277KB.** **Zero on loss.** With one continuous ebook there are no EOS tokens in the training data, so stopping on EOS is meaningless until the corpus contains multiple documents. It becomes relevant only after adding a multi-document corpus: then you need EOS between books, `ignore_index` masking of boundary positions, and EOS stopping. Cheap to add correctly at that point.

**Effort.** Low (~10 lines), but only meaningful with multi-doc data.

**Verdict: LATER, bundled with the multi-document data pipeline (rank #6).** Do not add EOS handling to a single-book corpus and call it a quality improvement.

---

## 12. What a 14.6M model on one ebook can honestly reach

**Metric recipe (implement first):**
1. Freeze a validation split of the ebook (e.g. last 10% by characters), never train on it.
2. Report `BPB = (val_loss_nats / ln 2) / bytes_per_token` on **non-overlapping** 512-token chunks, plus the uniform floor `ln(50257)/ln2 / bytes_per_token`.
3. Report train BPB on the same chunking to expose overfitting.
4. Generate from 5–10 fixed prompts at temperatures 0.8 and 1.0 with fixed seeds; store outputs for before/after comparison. Optionally score with a small rubric (grammar, consistency, repetition) rather than an LLM judge.

**Expected numbers (researcher inference; verify by measuring):**

| Model | BPB (in-domain held-out) | Notes |
|---|---:|---|
| Uniform over 50,257 tokens | ~3.9 | `15.62 bits/token ÷ ~4.0 bytes/token` |
| Unigram-frequency baseline | ~3.0–3.4 | guessing from token frequencies only; cheap sanity check |
| Current recipe (14.6M, 50k BPE, 8×128, ~1,000 epochs) | **~1.6–2.2** (wide uncertainty) | depends on how much of the val slice is memorized-adjacent; measure train BPB too |
| After more same-domain data + tying + smaller vocab + retune | ~1.2–1.7 | plausible "honest good" target; do not promise |

**Context for calibration:** GPT-2 small (124M) reaches roughly ~1.0–1.2 BPB on general English web text, but that is *out-of-domain generalization*; a tiny model on a held-out slice of the *same* book is an in-domain task, so a number in the 1.x range is genuinely good, and a number above 3.0 means the model has learned little beyond token frequency. Do not compare across corpora or tokenizers.

**Ceiling intuition:** with ~70k unique training tokens and a 14.6M model, the achievable held-out loss is bounded by how predictable the book's style is, not by capacity. If train BPB keeps falling while val BPB rises, the fix is regularization/data (dropout, weight decay, fewer epochs, more books), not architecture.

---

## Ranked summary (top 8)

| # | Change | Why | Effort | Expected effect here | Verdict |
|---|---|---|---|---|---|
| 1 | **BPB + fixed-seed generation eval script** | Makes everything else measurable; catches overfitting and split bugs; tokenizer-invariant | Low | 0 direct; essential instrument | **Implement now** |
| 2 | **More/cleaner same-domain text + dedup** | At 0.005 tokens/param the model is data-starved; small-model evidence says quality dominates quantity | Low–Med | Largest real BPB gain (inference: −0.2 to −0.6 BPB) | **Implement now** |
| 3 | **Weight tying** | Frees 6.43M/14.6M params (44%); literature ties it to better perplexity; removes output bias | Very low | Neutral-to-better BPB; or same quality at ~8.1M | **Implement now** |
| 4 | **Smaller tokenizer (4k–16k BPE; later byte-level)** | 89% of params are vocab tables; TinyStories used top-10k; BPB lets you compare fairly | Medium | Better params/token efficiency; smaller model; medium confidence | **Implement now/next** |
| 5 | **Retune depth/width (deep-thin) + modern blocks** | MobileLLM: deep-thin wins at 125M; spend freed params on layers | Low–Med | Small (~<0.1 BPB); architecture is second-order to data | **Later** |
| 6 | **Multi-doc packing + EOS masking/stopping** | Only matters once corpus is >1 document; fixes known issue | Low | ~0 on single book; needed for corpus expansion | **Later (with #2)** |
| 7 | **TinyStories-style synthetic corpus as optional dataset** | Strongest proof tiny models can be fluent on narrow data (2.5M > GPT-2 XL on stories) | Low if downloaded | High if the goal is fluent stories; changes premise | **Later/optional** |
| 8 | **WSD schedule (and maybe Muon)** | SmolLM2 135M used WSD; nanochat uses Muon for speed | Low–Med | Small; test only if BPB curve suggests headroom | **Later** |

**Skip:** GPT-2 logit distillation (measured harm at 7–19M students), multi-token prediction (evidence at 130M/10M words), curriculum and sequence-length schedules (no gain in BabyLM; pays off with long docs/large compute), multi-stage data mixtures (135M preferred single-stage), Phi-style synthetic textbook generation (1.3B/token scale), MMLU/BLiMP-style benchmarks (near-noise at this scale; BabyLM EWoK max 58.4%, most near chance).

---

## Token-budget flags (do not chase these at 277KB)

| Practice | Where it pays off | Evidence |
|---|---|---|
| Multi-stage data mixing / annealing | 135M–1.7B models, trillions of tokens | SmolLM2-135M did *not* need it; 1.7B did ([2502.02737](https://arxiv.org/abs/2502.02737)) |
| Off-the-shelf teacher distillation | Teacher in-domain and student ≥~100M | BabyLlama-2 345M/10M words; harm at 7–19M ([2409.17312](https://arxiv.org/abs/2409.17312), [2026 study](https://zenodo.org/records/24567324/files/weldeananiya-2026-offtheshelf-teacher-distillation-tinystories.pdf)) |
| Multi-token prediction | ≥130M params and ≥10M words | [Aynetdinov & Akbik, 2025](https://aclanthology.org/2025.babylm-main.41/) |
| Sequence-length curriculum | Long documents, compute-bound training | [Pouransari et al., 2024](https://arxiv.org/abs/2405.13226) |
| Deep-thin (30+ layers) | 125M–1B params, billions of tokens | [MobileLLM, 2024](https://arxiv.org/abs/2402.14905) — but cheap enough to try after tying |
| Small vocabulary | Pays off most when embedding share is large — this repo | [2402.02791](https://arxiv.org/abs/2402.02791); [2405.14159](https://arxiv.org/abs/2405.14159) |
| Textbook-quality synthetic corpora | ≥1B param, ≥1B tokens generated | [Phi-1, 2023](https://arxiv.org/abs/2306.11644) |

---

## Contradictions

1. **Does weight tying help or hurt?** Press & Wolf (2017), Bertolotti & Cazzola (2024), and MobileLLM (2024) find tying is neutral-to-helpful (MobileLLM: −0.2 pts for 11.8% fewer params). SLLama (2025) claims tying "significantly diminishes linguistic competence" at 10M tokens. The SLLama comparison is not size-controlled (2.4M tied vs 4.4M untied), so the conflict is unresolved but likely capacity-driven. For this repo, tying + keeping the parameter budget resolves the tension either way.
2. **Smaller vs larger vocabulary.** Tiny/small-model work (TinyStories top-10k, GPT-wee 4k–16k, PanGu-π compact tokenizer) favors compact vocabularies; larger-scale tokenizer studies find 33k/50k best in English ([2310.08754](https://arxiv.org/abs/2310.08754), [ACL 2025](https://aclanthology.org/2025.findings-acl.57.pdf)). The reconciliation is parameter share: at 14.6M the vocab is 89% of the model, so compact wins; at 1B+ it is a few percent. Measure with BPB; do not assume.
3. **Distillation.** BabyLlama-2 (2024) shows strong gains from ensemble distillation at 345M on 10M words; the 2026 TinyStories study shows harm from off-the-shelf GPT-2 teachers at 7–19M. Likely explained by teacher domain match and student capacity, but not fully isolated.

---

## Missing evidence

- No published BPB/perplexity numbers for a ~14.6M GPT-2-style model trained on a single 277KB literary ebook. The baseline range in §12 is informed inference, not measured evidence.
- No head-to-head, size-controlled study of weight tying at ~10–20M params on a single-book corpus.
- No evidence on how far a small-BPE tokenizer (4k–8k) changes held-out BPB specifically at ~15M params and <1M tokens; the available tokenizer studies are mostly larger or multilingual.
- The 2026 off-the-shelf distillation study is a pre-print with a corrected metric bug and single-seed generalization parts; treat its exact magnitudes as provisional.
- TinyStories' 2023 scaling curves contain exact loss/BPB values in tables that were not fully extracted here; the qualitative claims and model sizes are verified from the paper's text.

---

## Sources

**Kept**
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English? (Eldan & Li, 2023)](https://arxiv.org/abs/2305.07759) — model sizes 1M–80M, top-10k vocab, 2.5M > GPT-2 XL on story continuations, eval protocol.
- [SmolLM2: When Smol Goes Big (Allal et al., 2025)](https://arxiv.org/abs/2502.02737) — 135M/2T tokens, GQA, WSD, single-stage high-quality data for small models.
- [MobileLLM (Liu et al., ICML 2024)](https://arxiv.org/abs/2402.14905) — deep-thin, embedding sharing numbers, GQA, SwiGLU at 125M/350M.
- [Findings of the Second BabyLM Challenge (Hu et al., 2024)](https://arxiv.org/abs/2412.05149) — 10M/100M word budgets, eval suite, near-chance EWoK.
- [Is Training Data Quality or Quantity More Impactful to Small LM Performance (Sajith & Kathala, 2024)](https://arxiv.org/abs/2411.15821) — quality > quantity; duplication harms.
- [BabyLlama-2 (Tastet & Timiryasov, 2024)](https://arxiv.org/abs/2409.17312) — in-domain ensemble distillation at 345M.
- [Does an Off-the-Shelf Teacher Help Small Students? (Weldeananiya, 2026)](https://zenodo.org/records/24567324/files/weldeananiya-2026-offtheshelf-teacher-distillation-tinystories.pdf) — direct negative evidence for GPT-2 distillation at 7–19M.
- [Babies Learn to Look Ahead: MTP in Small LMs (Aynetdinov & Akbik, 2025)](https://aclanthology.org/2025.babylm-main.41/) — MTP at 130M/10M words.
- [Using the Output Embedding to Improve Language Models (Press & Wolf, 2017)](https://aclanthology.org/E17-2025/) and [By Tying Embeddings You Are Assuming the Distributional Hypothesis (Bertolotti & Cazzola, 2024)](https://proceedings.mlr.press/v235/bertolotti24a.html) — tying evidence.
- [SLLama (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.1198.pdf) — the contrary tying result.
- [Super Tiny Language Models (Hillier et al., 2024)](https://arxiv.org/abs/2405.14159) — embedding share 45–62%, byte-level tokenization, weight tying discussion.
- [GPT-wee (BabyLM 2023)](https://aclanthology.org/2023.conll-babylm.2.pdf) — 4k/8k/16k vocabularies at 0.42M–7.52M params.
- [Tokenizer Choice For LLM Training: Negligible or Crucial? (2024)](https://arxiv.org/abs/2310.08754) — larger vocab better at larger scale.
- [nanochat (Karpathy, 2025–2026)](https://github.com/karpathy/nanochat) — `val_bpb` metric, depth dial, Muon, GPT-2-speedrun leaderboard.
- [Less is More: Curriculum Learning for BabyLMs (Salhan et al., 2024)](https://aclanthology.org/2024.conll-babylm.15/) — curriculum gains not considerable.
- [Dataset Decomposition (Pouransari et al., NeurIPS 2024)](https://arxiv.org/abs/2405.13226) — sequence-length curriculum at scale.
- [Phi-1: Textbooks Are All You Need (Gunasekar et al., 2023)](https://arxiv.org/abs/2306.11644) — curated synthetic data at 1.3B.
- [Byte Latent Transformer (Pagnoni et al., 2024)](https://arxiv.org/abs/2412.09871) — BPB definition and tokenizer-invariance.

**Rejected/deprioritized**
- MiniMind (GitHub) — useful existence proof of 26M models trained from scratch, but its training corpus is thousands of times larger and its code is a full-stack pipeline, not a single small change for this repo.
- Akin & PanGu-π Pro — relevant tokenizer point kept, but architecture/reporting is at 7B-scale.
- SEO summaries and model-index pages — used only for discovery; claims traced back to the papers above.

---

## Next steps

1. Write `evaluate.py`: non-overlapping-chunk BPB + uniform floor + train/val gap + fixed-seed generation dump. Record the current checkpoint's baseline in `research/` before changing anything.
2. Try weight tying (two-line change) and reproduce the same BPB protocol; compare at equal steps, then at equal parameter budget (deepen).
3. Fix the split round-trip/shift issue and add a tiny multi-ebook/filtered corpus loader; re-measure BPB with a held-out passage from each book.
4. Only after those: train a small BPE tokenizer (8k) on the corpus, retune context length, and compare BPB per token and per byte. Save a byte-level branch as an educational alternative.
5. Keep the skip list visible in the README so future contributors do not add distillation/MTP/curricula without first producing a corpus large enough to make them measurable.

```acceptance-report
{
  "criteriaSatisfied": [
    {
      "id": "criterion-1",
      "status": "satisfied",
      "evidence": "Research brief written in markdown with ranked findings, citations with years/links, per-item expected effects and effort/verdicts, explicit contradictions, missing evidence, and a top-8 ranked summary; residual risks stated."
    }
  ],
  "changedFiles": [
    "C:\\Users\\User\\.pi\\agent\\sessions\\--E--dev-AI--\\subagent-artifacts\\outputs\\b36fdabc-e542-44cb-95da-cf67dd97e87d\\task-4.md"
  ],
  "testsAddedOrUpdated": [],
  "commandsRun": [],
  "validationOutput": [
    "Codebase inspected: README.md, config.py, lm.py, train.py, main.py confirm 14.6M params, 50,257 vocab, untied embeddings, val_split=0.1, no EOS handling, no BPB metric.",
    "Primary sources fetched and read for TinyStories, MobileLLM, SmolLM2, BabyLM 2024, distillation study, MTP study, SLLama, Super Tiny LMs; searches plus fetches used."
  ],
  "residualRisks": [
    "Honest baseline BPB range (~1.6-2.2) is researcher inference, not measured; must be validated by running the proposed eval script.",
    "The 2026 off-the-shelf distillation study is a pre-print with corrected-metric caveats; exact harm magnitudes should be treated as provisional.",
    "Tied-embedding evidence conflicts between MobileLLM and SLLama; brief flags this and recommends measuring at equal parameter budget.",
    "Exact token count / bytes-per-token of the 277KB ebook was estimated (~4.0 bytes/token), not measured; brief states this."
  ],
  "noStagedFiles": true,
  "diffSummary": "Added research brief markdown artifact; no code changes.",
  "reviewFindings": [
    "no blockers"
  ],
  "manualNotes": "Authoritative output path used per the Output section; the brief was NOT written to E:/dev/AI/smallLM/research/04-small-model.md because the run's output section declares the artifact path authoritative and says to ignore other destinations. The parent can copy the artifact there if desired. Top-8 ranked changes: (1) BPB + fixed-seed generation eval script, (2) more/cleaner same-domain data + dedup, (3) weight tying, (4) smaller tokenizer, (5) depth/width retune + modern blocks, (6) multi-doc packing + EOS, (7) TinyStories-style optional corpus, (8) WSD schedule. Skip: GPT-2 logit distillation, multi-token prediction, curriculum/sequence-length schedules, multi-stage data mixing, Phi-style synthetic textbook generation."
}
```
