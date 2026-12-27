# Paper citations and paper figures plan

Every chapter already has one figure (`docs/diagrams/<id>.html`) showing the
change. This pass adds two things to every chapter:

1. A `## Paper` section at the end of `docs/chapters/<id>.md` (after
   `## What to notice`) with the primary citation(s) and one line:
   `**Paper figure:** [open the figure](../diagrams/<id>_paper.html)`
2. A new mechanism diagram built from `scripts/diagram_specs/<id>_paper.py`
   and rendered to `docs/diagrams/<id>_paper.html`.

The site generator embeds the paper figure at the marker line inside the
chapter, between two prose blocks, and the standalone file stays linked.

## What the Paper section must contain

- A short heading `## Paper`, then 1 to 3 short paragraphs or a compact bullet
  list of references. Each reference: authors (year), title in quotes, link,
  and one sentence on what the paper contributed or reported that is relevant
  to this chapter. Cite only claims checked in the abstract or body and in
  `research/` notes. Never invent a figure number, a result, or a sample size.
- The exact marker line, once:
  `**Paper figure:** [open the figure](../diagrams/<id>_paper.html)`
- After the marker (or before it), one or two sentences explaining what the
  figure shows and how it maps to this chapter's code and numbers. If a figure
  in the paper inspired it, say "Redrawn after Figure N of ..." only when you
  verified the figure exists in the paper HTML/PDF yourself. Otherwise say
  "Drawn from the method in ..." and do not name a figure number.
- Keep ASCII only: no em dashes, no unicode arrows, no Greek letters (write
  `theta`, `sigma`, `x`), no smart quotes.
- Do not change measured Result tables, existing sections, Run it commands,
  or the existing chapter figure.
- At most 1 or 2 primary references and 1 or 2 supporting references. If the
  chapter has no primary research paper (systems measurement), say so plainly
  in the Paper section and cite the closest paper or official documentation.

## What the paper figure must be

- A mechanism diagram that explains the paper's idea, not a copy of the
  existing chapter pipeline figure. Follow the rules in
  `scripts/diagram_specs/README.md` and read the Diagram Design references in
  the skill directory first.
- Use the shared kit (`scripts/diagram_kit.py`). Default light skin only,
  960 x 600 viewBox, 40px margin, 4px grid, at most 9 nodes, 12 arrows,
  2 focal accent nodes, orthogonal rounded elbows, masked uppercase labels of
  at most 14 characters, legend at the bottom.
- Show the mechanism with real shapes, numbers, and a small worked example
  where useful. Any measured number must come from `results/<id>.json`,
  `docs/RESULTS.md`, `docs/chapters/<id>.md`, or running the chapter model.
- Prefer redrawing the relevant figure from the paper when the paper has one
  (for example a two-panel attention diagram, a rotation sketch, a matrix
  bias, an architecture stack). Put a source note line in the SVG such as
  `ADAPTED FROM FIG. 2 OF VASWANI ET AL. (2017)` when verified, or
  `METHOD: SU ET AL. (2021)` when not naming a figure.
- ASCII only in the spec and output. No em dashes, unicode arrows, or Greek
  letters.
- Build and check from the repo root:
  `python scripts/build_diagram.py <id>_paper`
  `python C:/Users/User/.agents/skills/diagram-design/scripts/self_check.py docs/diagrams/<id>_paper.html`
  `python C:/Users/User/.agents/skills/diagram-design/scripts/verify_geometry.py docs/diagrams/<id>_paper.html`
  Both checks must report zero findings. Also export a PNG once and look at
  it before calling the figure done:
  `python C:/Users/User/.agents/skills/diagram-design/scripts/export_png.py docs/diagrams/<id>_paper.html <existing dir>/<id>_paper.png 1`

## Citation map and figure focus

Links are verified unless marked optional. Use the exact title and year.

### Group A

- ch00_metric:
  - Shannon (1948), "A Mathematical Theory of Communication", Bell System
    Technical Journal 27(3), 379-423,
    https://doi.org/10.1002/j.1538-7305.1948.tb01338.x. Establishes entropy and
    cross-entropy as expected code length in bits.
  - Sennrich, Haddow and Birch (2016), "Neural Machine Translation of Rare
    Words with Subword Units", https://arxiv.org/abs/1508.07909. Byte-pair
    encoding and the 50,257-token GPT-2 vocabulary come from this line of work
    and Radford et al. (2019), https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf.
  - Figure focus: how a model's next-token distribution turns into bits per
    byte: pick the true token, score -log2 p (bits), average over tokens,
    divide by 4.0701 bytes per token; show uniform 3.837 vs unigram 2.0799.
- ch01_bigram:
  - Shannon (1948) as above (n-gram approximation of English).
  - Jurafsky and Martin, "Speech and Language Processing" (3rd ed. draft),
    chapter 3, "N-gram Language Models",
    https://web.stanford.edu/~jurafsky/slp3/3.pdf. Bigram probabilities,
    smoothing, interpolation and backoff.
  - Figure focus: bigram matrix P(next | previous): 50,257 rows by columns,
    counts in each row normalized; sparse rows smooth toward the unigram prior;
    show a tiny worked 3-token row and the measured 1.3245 BPB.
- ch02_mlp:
  - Bengio, Ducharme, Vincent and Janvin (2003), "A Neural Probabilistic
    Language Model", JMLR 3, 1137-1155,
    https://jmlr.org/papers/v3/bengio03a.html.
  - Figure focus: redraw the Bengio 2003 architecture (context words -> lookup
    table -> concatenated embeddings -> hidden layer -> softmax over the
    vocabulary; the paper Figure 1 if verified). Adapt to this chapter's
    window, embedding width and MLP widths from the model code.
- ch03_attention:
  - Bahdanau, Cho and Bengio (2015), "Neural Machine Translation by Jointly
    Learning to Align and Translate", https://arxiv.org/abs/1409.0473.
  - Vaswani et al. (2017), "Attention Is All You Need",
    https://arxiv.org/abs/1706.03762.
  - Figure focus: one causal attention head: Q, K, V shapes from the chapter
    code, scores = Q K^T / sqrt(head_dim), causal mask, softmax rows, weighted
    sum of V. Redraw Vaswani Figure 2 (scaled dot-product attention) if
    verified, with the causal triangle added.
- ch04_transformer:
  - Vaswani et al. (2017), https://arxiv.org/abs/1706.03762 (transformer
    block, multi-head attention, residual + LayerNorm).
  - Radford et al. (2019), GPT-2,
    https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
    (decoder-only LM, learned positions, pre-LN variant used here).
  - He, Zhang, Ren and Sun (2016), "Deep Residual Learning for Image
    Recognition", https://arxiv.org/abs/1512.03385 (residual connections).
  - Xiong et al. (2020), "On Layer Normalization in the Transformer
    Architecture", https://arxiv.org/abs/2002.04745 (pre-LN stability).
  - Figure focus: one pre-LN decoder block with residual paths, eight heads,
    shapes (B, T, 128), 4x ReLU MLP, final LayerNorm and output projection;
    redraw Vaswani Figure 1 (decoder side) if verified. Include 14,564,945
    parameters and 0.8665 BPB.
- ch15_modern:
  - Touvron et al. (2023), "LLaMA: Open and Efficient Foundation Language
    Models", https://arxiv.org/abs/2302.13971 (RMSNorm, SwiGLU, RoPE in an
    open model); Llama 2 for GQA:
    https://arxiv.org/abs/2307.09288 optional.
  - The six source papers: Press and Wolf (2017) arXiv:1608.05859, Zhang and
    Sennrich (2019) arXiv:1910.07467, Dao et al. (2022) arXiv:2205.14135,
    Shazeer (2020) arXiv:2002.05202, Su et al. (2021) arXiv:2104.09864,
    Ainslie et al. (2023) arXiv:2305.13245.
  - Figure focus: composition: six source chips (tying, RMSNorm, SDPA, SwiGLU,
    RoPE, GQA) feed the chapter 15 block; mark params 7,820,544, BPB 0.7926,
    328 s, 60,997 tokens/s. Make it distinct from the existing layer stack.

### Group B

- ch05_tying:
  - Press and Wolf (2017), "Using the Output Embedding to Improve Language
    Models", https://arxiv.org/abs/1608.05859.
  - Inan, Khosravi and Socher (2017), "Tying Word Vectors and Word
    Classifiers: A Loss Framework for Language Modeling",
    https://arxiv.org/abs/1611.01462.
  - Figure focus: one shared E matrix (50,257 x 128) serving lookup rows and
    output projection rows; gradients from both paths add; parameters fall
    14,564,945 -> 8,081,792; BPB 0.8571.
- ch06_norm:
  - Ba, Kiros and Hinton (2016), "Layer Normalization",
    https://arxiv.org/abs/1607.06450.
  - Zhang and Sennrich (2019), "Root Mean Square Layer Normalization",
    https://arxiv.org/abs/1910.07467.
  - Figure focus: LayerNorm vs RMSNorm as two subgraphs with formulas (mean
    and variance plus bias vs mean of squares, rsqrt, weight only); shapes
    (B, T, 128); 17 norms x 128 bias = 2,176 params removed; BPB 0.8681.
- ch07_sdpa:
  - Dao et al. (2022), "FlashAttention: Fast and Memory-Efficient Exact
    Attention with IO-Awareness", https://arxiv.org/abs/2205.14135.
  - Milakov and Gimelshein (2018), "Online normalizer calculation for
    softmax", https://arxiv.org/abs/1805.02867.
  - PyTorch scaled dot-product attention documentation,
    https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html
    optional implementation reference.
  - Figure focus: tiled attention with online softmax: Q and K blocks produce
    a score tile, update running max m and running sum l, rescale the output
    accumulator, never store the T x T matrix. Include the measured 63,325
    tokens/s and 0.8652 BPB. Redraw FlashAttention Figure 1/2 if verified.
- ch08_swiglu:
  - Shazeer (2020), "GLU Variants Improve Transformer",
    https://arxiv.org/abs/2002.05202.
  - Dauphin, Fan, Auli and Grangier (2017), "Language Modeling with Gated
    Convolutional Networks", https://arxiv.org/abs/1612.08083 (GLU).
  - Figure focus: gate, up, down projections: silu(W_gate x) * W_up x, then
    down; no biases; width 128 -> 344 -> 128; parameter match 3*128*344 =
    132,096 vs 2*128*512 = 131,072; BPB 0.8379. Redraw the gated-unit sketch
    from the papers if verified.
- ch09_rope:
  - Su et al. (2021), "RoFormer: Enhanced Transformer with Rotary Position
    Embedding", https://arxiv.org/abs/2104.09864.
  - Figure focus: rotate adjacent channel pairs inside each head; pair j at
    position t rotates by theta = t * 10000^(-2j/16) (verify base and pair
    count in the chapter code); show the 2D rotation and why q_t . k_s depends
    on t - s. Redraw RoFormer Figure 1 if verified; params 14,499,409, BPB
    0.7999.

### Group C

- ch10_alibi:
  - Press, Smith and Lewis (2022), "Train Short, Test Long: Attention with
    Linear Biases Enables Input Length Extrapolation",
    https://arxiv.org/abs/2108.12409.
  - Figure focus: bias matrix -m_h * (i - j) on the causal triangle with
    slopes 0.5, 0.25, ..., 0.00390625 for 8 heads; show head 0 local and head
    7 far; note the measured row is invalid pending a rerun (no BPB number).
    Redraw the paper's bias/extrapolation figure if verified.
- ch11_gqa:
  - Ainslie et al. (2023), "GQA: Training Generalized Multi-Query Transformer
    Models from Multi-Head Checkpoints", https://arxiv.org/abs/2305.13245.
  - Shazeer (2019), "Fast Transformer Decoding: One Write-Head is All You
    Need", https://arxiv.org/abs/1911.02150 (multi-query attention).
  - Figure focus: 8 query heads in 2 groups sharing 2 KV heads; cache falls
    from 256 to 64 numbers per layer per token; params 14,368,337; BPB 0.8826.
    Redraw Ainslie Figure 1/2 if verified.
- ch12_shape:
  - Liu et al. (2024), "MobileLLM: Optimizing Sub-billion Parameter Language
    Models for On-Device Use Cases", https://arxiv.org/abs/2402.14905.
  - Kaplan et al. (2020), "Scaling Laws for Neural Language Models",
    https://arxiv.org/abs/2001.08361 (shape trade-offs within a wide range).
  - Figure focus: same 14.5M budget, two shapes: 8 layers x width 128 (0.8665
    BPB, 35,963 tokens/s, 556 s) vs 43 layers x width 96 (0.8112 BPB, 9,822
    tokens/s, 2036 s); deep and thin per MobileLLM. Verify numbers in
    results/ch12_shape.json.
- ch13_vocab:
  - Sennrich, Haddow and Birch (2016), "Neural Machine Translation of Rare
    Words with Subword Units", https://arxiv.org/abs/1508.07909.
  - Tao et al. (2024), "Scaling Laws with Vocabulary: Larger Models Deserve
    Larger Vocabularies", https://arxiv.org/abs/2407.13623.
  - Eldan and Li (2023), "TinyStories: How Small Can Language Models Be and
    Still Speak Coherent English?", https://arxiv.org/abs/2305.07759 (top-10K
    vocabulary used in the paper).
  - Figure focus: BPE merge steps on a toy word list (or Sennrich Figure 1 if
    verified) and the vocabulary trade: 50,257 -> 8,192; params 14,564,945 ->
    3,754,240; BPB 0.8636; 55,136 tokens/s vs 35,963. Verify numbers in
    results/ch13_vocab.json.
- ch14_mla:
  - DeepSeek-AI (2024), "DeepSeek-V2: A Strong, Economical, and Efficient
    Mixture-of-Experts Language Model", https://arxiv.org/abs/2405.04434.
  - Mehta et al. (2025), "Latent Multi-Head Attention for Small Language
    Models", https://arxiv.org/abs/2506.09342.
  - Figure focus: h (128) -> kv_down -> c_KV (64) -> k_up/v_up -> K, V per
    head; cache stores only c_KV, 64 vs 256 numbers per token per layer;
    params 14,499,409; BPB 0.9136. Redraw DeepSeek-V2 Figure 2 simplified
    (no decoupled RoPE) if verified; note the simplification in prose.

### Group D

- ch16_schedule:
  - Radford et al. (2019), GPT-2 (scaled residual init),
    https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf.
  - Vaswani et al. (2017), https://arxiv.org/abs/1706.03762 (warmup).
  - Loshchilov and Hutter (2017), "SGDR: Stochastic Gradient Descent with
    Warm Restarts", https://arxiv.org/abs/1608.03983 (cosine annealing).
  - Hu et al. (2024), "MiniCPM: Unveiling the Potential of Small Language
    Models with Scalable Training Strategies", https://arxiv.org/abs/2404.06395
    (WSD: warmup-stable-decay).
  - Haegele et al. (2024), "Scaling Laws and Compute-Optimal Training Beyond
    Fixed Training Durations", https://arxiv.org/abs/2405.18392 optional.
  - Figure focus: two-panel: left residual init 0.02 -> 0.005 (1/sqrt(16));
    right LR curves cosine vs WSD over 5000 steps with 150-step warmup; BPB
    0.8465, 14,564,945 params, 558 s.
- ch17_optimizer:
  - Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization",
    https://arxiv.org/abs/1711.05101.
  - Figure focus: AdamW update diagram: first and second moments, bias
    correction, decoupled decay on 2-D weights (0.1) and zero decay on 1-D
    params; BPB 0.8621; 14,564,945 params. Redraw AdamW Algorithm 2 as a
    block diagram; cite figure only if verified.
- ch17_muon:
  - Jordan (2024), "Muon: An optimizer for hidden layers in neural networks",
    https://kellerjordan.github.io/posts/muon/ (published December 8, 2024).
  - Liu et al. (2025), "Muon is Scalable for LLM Training",
    https://arxiv.org/abs/2502.16982.
  - Bernstein and Newhouse (2024), "Modular Duality in Deep Learning",
    https://arxiv.org/abs/2410.21265 optional theory reference.
  - Figure focus: read `smalllm/core/optim.py`: momentum buffer, Nesterov mix,
    Newton-Schulz orthogonalization (5 steps), rectangular scale
    max(1, rows/cols)^0.5, Muon lr 0.02 on 2-D hidden matrices, AdamW on
    embedding/head/1-D; BPB 0.7679, 653 s, 30,618 tokens/s. Draw the update
    pipeline and the orthogonalization sketch (Muon blog figure if verified).
- ch18_precision:
  - Micikevicius et al. (2018), "Mixed Precision Training",
    https://arxiv.org/abs/1710.03740.
  - Chen, Xu, Zhang and Guestrin (2016), "Training Deep Nets with Sublinear
    Memory Cost", https://arxiv.org/abs/1604.06174 (gradient checkpointing).
  - Ansel et al. (2024), "PyTorch 2: Faster Machine Learning Through Dynamic
    Python Bytecode Transformation and Graph Compilation", ASPLOS 2024,
    https://doi.org/10.1145/3620665.3640366.
  - Figure focus: forward/backward map: one fused qkv (128 x 384) split to
    q, k, v; fp16 autocast with fp32 master weights; checkpointed blocks
    recomputed in backward; fused AdamW; measured no-BPB change vs chapter 04
    (verify the exact result in results/ch18_precision.json) and 544 s,
    36,726 tokens/s.
- ch19_batch:
  - Goyal et al. (2017), "Accurate, Large Minibatch SGD: Training ImageNet in
    1 Hour", https://arxiv.org/abs/1706.02677 (linear scaling rule and
    warmup).
  - Smith et al. (2018), "Don't Decay the Learning Rate, Increase the Batch
    Size", https://arxiv.org/abs/1711.00489.
  - Figure focus: four micro-batches of 16, loss divided by 4, gradients
    accumulate, one optimizer step -> effective batch 64; 20M tokens gives
    610 steps vs 2441, lr fixed at 1e-3, BPB 1.0596; show why the step count
    drops. Verify numbers in results/ch19_batch.json.

### Group E

- ch20_pipeline:
  - No primary research paper: state that this is a systems measurement.
    Background: Murray et al. (2021), "tf.data: A Machine Learning Data
    Processing Framework", https://arxiv.org/abs/2101.12127 optional; PyTorch
    DataLoader documentation, https://docs.pytorch.org/docs/stable/data.html.
  - Figure focus: materialized windows vs on-the-fly Batcher: startup time,
    memory, batches/s, plus DataLoader workers 0/2/4. Use the exact measured
    numbers in docs/chapters/ch20_pipeline.md and results/ch20_pipeline.json.
- ch21_data:
  - Kaplan et al. (2020), "Scaling Laws for Neural Language Models",
    https://arxiv.org/abs/2001.08361.
  - Hoffmann et al. (2022), "Training Compute-Optimal Large Language Models",
    https://arxiv.org/abs/2203.15556.
  - Muennighoff et al. (2023), "Scaling Data-Constrained Language Models",
    https://arxiv.org/abs/2305.16264 (repeated data loses value; up to about
    4 epochs helps).
  - Figure focus: a line or bar chart: BPB vs unique data fraction 10/25/50/100%
    and 100% x2, x4 copies using the exact values from results/ch21_data.json
    or the chapter page; show repetition is not new data. Redraw Muennighoff
    Figure 1/2 style if verified.
- ch22_regularization:
  - Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014),
    "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", JMLR
    15, 1929-1958, https://jmlr.org/papers/v15/srivastava14a.html.
  - Loshchilov and Hutter (2019), "Decoupled Weight Decay Regularization",
    https://arxiv.org/abs/1711.05101.
  - Figure focus: dropout training (random mask, scale 1/(1-p), dropout 0.1
    default in the model) vs inference (no mask); weight decay on 2-D matrices
    only; sweep grid dropout 0.0/0.1/0.3 and weight_decay 0.0/0.1/0.3 with no
    measured row yet; say so plainly. Redraw Srivastava Figure 1/2 if
    verified.
- ch23_kv_cache:
  - Vaswani et al. (2017), https://arxiv.org/abs/1706.03762.
  - Shazeer (2019), "Fast Transformer Decoding: One Write-Head is All You
    Need", https://arxiv.org/abs/1911.02150 (KV cache cost in autoregressive
    decoding); Child et al. (2019), "Generating Long Sequences with Sparse
    Transformers", https://arxiv.org/abs/1904.10509 optional.
  - Paine et al. (2016), "Fast Wavenet Generation Algorithm",
    https://arxiv.org/abs/1611.09482 optional (incremental caching).
  - Figure focus: prefill T prompt tokens -> cache K/V per layer; decode step
    one new token appends K/V and attends over the cache; compare with full
    recompute each step; CPU tokens/s 123.68 -> 225.99 from
    results/inference_bench.json (verify).
- ch24_static_cache:
  - Kwon et al. (2023), "Efficient Memory Management for Large Language Model
    Serving with PagedAttention", https://arxiv.org/abs/2309.06180 (KV cache
    memory management and fragmentation).
  - Hugging Face Transformers KV cache documentation,
    https://huggingface.co/docs/transformers/main/en/kv_cache (static cache
    design).
  - Figure focus: dynamic cache grow with torch.cat each step (copy and
    reallocate) vs preallocated fixed buffer (B, 8, 512, 16) per layer; write
    at cursor, mask unused slots with -inf; stable shapes for compile; CPU
    tokens/s 231.74 from results/inference_bench.json (verify).

### Group F

- ch25_last_logits:
  - No separate paper: state that this is a slicing optimization of
    next-token generation. Cite Radford et al. (2019), GPT-2,
    https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
    and Vaswani et al. (2017), https://arxiv.org/abs/1706.03762.
  - Figure focus: forward_hidden gives (B, T, 128); training projects all T
    rows through lm_head; generation keeps only row T-1 -> (B, 1, 128) ->
    logits (B, 1, 50257); head FLOPs fall by a factor of T; CPU tokens/s
    210.95 from results/inference_bench.json (verify).
- ch26_sampling:
  - Holtzman et al. (2020), "The Curious Case of Neural Text Degeneration",
    https://arxiv.org/abs/1904.09751 (nucleus / top-p sampling).
  - Fan, Lewis and Dauphin (2018), "Hierarchical Neural Story Generation",
    https://arxiv.org/abs/1805.04833 (top-k sampling).
  - Keskar et al. (2019), "CTRL: A Conditional Transformer Language Model
    for Controllable Generation", https://arxiv.org/abs/1909.05858
    (repetition penalty); Hinton, Vinyals and Dean (2015), "Distilling the
    Knowledge in a Neural Network", https://arxiv.org/abs/1503.02531
    (temperature) optional.
  - Figure focus: decode pipeline with an example probability distribution:
    logits -> repetition penalty -> temperature (divide) -> top-k / top-p
    truncate and renormalize -> sample; greedy = argmax; temperature 0 stops
    randomness; EOS stop. Redraw Holtzman Figure 1 if verified.
- ch27_speculative:
  - Leviathan, Kalman and Matias (2023), "Fast Inference from Transformers
    via Speculative Decoding", https://arxiv.org/abs/2211.17192.
  - Chen et al. (2023), "Accelerating Large Language Model Decoding with
    Speculative Sampling", https://arxiv.org/abs/2302.01318.
  - Saxena (2023), "Prompt Lookup Decoding",
    https://github.com/apoorvumang/prompt-lookup-decoding (the training-free
    drafter used here).
  - Figure focus: last tokens match an earlier suffix (try lengths 3, 2, 1)
    -> draft up to 5 tokens -> one target forward verifies all -> keep
    matching prefix, replace first mismatch with target argmax, bonus token if
    all match; lossless under greedy; lookup stats from the chapter.
    Redraw Leviathan Figure 1 / Algorithm 1 if verified.
- ch28_quantization:
  - Dettmers, Lewis, Belkada and Zettlemoyer (2022), "LLM.int8(): 8-bit
    Matrix Multiplication for Transformers at Scale",
    https://arxiv.org/abs/2208.07339.
  - Frantar et al. (2023), "GPTQ: Accurate Post-Training Quantization for
    Generative Pre-trained Transformers", https://arxiv.org/abs/2210.17323.
  - Lin et al. (2024), "AWQ: Activation-aware Weight Quantization for LLM
    Compression and Acceleration", https://arxiv.org/abs/2306.00978 optional.
  - Figure focus: per output row absmax symmetric quantization: s =
    max|w| / qmax (127 for 8 bits, 7 for 4 bits), q = round(w / s), dequant
    w_hat = q * s; scales fp32 per row; int8 stored in int8 buffer, int4
    values in [-7, 7] stored in int8 buffer (verify byte accounting in the
    chapter); blocks quantized, embeddings/LayerNorm/head/bias stay fp32;
    measured BPB from results/ch28_quantization.json.
- ch29_batching:
  - Kwon et al. (2023), "Efficient Memory Management for Large Language Model
    Serving with PagedAttention", https://arxiv.org/abs/2309.06180
    (continuous batching and KV cache).
  - Yu et al. (2022), "Orca: A Distributed Serving System for
    Transformer-Based Generative Models", OSDI 2022,
    https://www.usenix.org/conference/osdi22/presentation/yu
    (iteration-level scheduling).
  - Figure focus: batch B rows with a finished mask; a row that emits EOS is
    overwritten with EOS and stops updating while other rows continue; no
    re-padding; batched greedy equals per-row generation; numbers from
    results/inference_bench.json for the chapter. Redraw Orca or PagedAttention
    batching figure if verified.

## Done report for each chapter

Send back: `<id> done; Paper section added; diagrams/<id>_paper.html built;
self_check OK; verify_geometry 0 findings; visual PNG checked; refs used`.
Mark any chapter where a check failed or a paper could not be verified.
