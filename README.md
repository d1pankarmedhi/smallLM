<div align="center">
<h1>smallLM</h1>
<p>A GPT-style language model small enough to read in one sitting, with a KV
cache that makes generation faster by not recomputing what it already knows.</p>

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or newer">
<img src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.7.1">
<img src="https://img.shields.io/badge/parameters-14.6M-informational" alt="14.6M parameters in the default config">
<img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license">

</div>

The default configuration is about 14.6M parameters. It trains on a single
plain-text file, generates tokens one at a time, and ships a benchmark script
that measures the speedup from caching attention keys and values.

```sh
pip install -r requirements.txt   # PyTorch 2.7.1, tiktoken, matplotlib, tqdm
python main.py train              # writes checkpoints/best_model.pt
python benchmark_kv_cache.py      # times cached vs uncached generation
```

## What the model does

Nothing more than this: given some tokens of text, predict the next one.

Everything in the repository exists to make that prediction efficient and
correct. Once you accept that one sentence, the rest of the architecture is
bookkeeping. Here is the whole stack on one page before we walk through it:

<p align="center">
  <img src="https://github.com/user-attachments/assets/271fe3e1-07cb-4cbd-a3ea-1f3d32d7d2d3" width="380" alt="Architecture diagram: tokenized input feeds token and positional embeddings, then stacked blocks of layer norm, multi-head attention with a residual add, layer norm and MLP with a residual add, then a final layer norm and LM head that produce the output.">
</p>
<p align="center"><sub>One transformer block, repeated <code>n_layer</code> times. Each sublayer is wrapped in a residual connection.</sub></p>

### 1. Text becomes tokens

`smalllm/tokenizer/tokenizer.py` wraps the GPT-2 byte-pair encoding from
`tiktoken`. Byte-pair encoding starts from single bytes and repeatedly merges
the most frequent adjacent pair. Frequent words end up as one token, rare
words break into pieces, and nothing is ever out of vocabulary. The table has
50,257 entries, and the last one is `<|endoftext|>`.

The wrapper exposes three things: `encode(text) -> list[int]`,
`decode(tokens) -> str`, and `vocab_size` (50257). The tokenizer is not
learned here. It is the GPT-2 vocabulary, loaded as a fixed lookup so the
training code only ever deals with integers.

The flow through the model looks like this:

<p align="center">
  <img src="https://github.com/user-attachments/assets/dbcad90f-0d78-4407-a48d-4973027fb9b2" width="520" alt="Tokenizer diagram: the sentence enjoyment of the long, sunny days. goes through a BPE tokenizer into eight tokens and eight token ids, which become token embeddings summed with positional embeddings of the same shape.">
</p>
<p align="center"><sub>A sentence, its BPE tokens, their ids, and the embedding tensor shapes. The diagram uses the 768-wide configuration from the <a href="#benchmark">benchmark</a>; the default config uses 128.</sub></p>

That is the whole input side. Eight tokens in, eight 768-wide vectors out,
for a batch of one. In the default configuration those vectors are 128 wide.

### 2. Tokens become a training signal

`smalllm/dataset/text_dataset.py` cuts the token stream into fixed-length
windows. Each window of `context_size` (512) tokens is an input, and the same
window shifted one position to the right is the target:

```
input:   t0   t1   t2   ...  t510
target:  t1   t2   t3   ...  t511
```

Every position predicts the next token, so one 512-token window is 512
separate training examples. `stride` controls how far the window advances
between samples; `stride=1` builds one window per token position.

The loss is cross entropy between the predicted distribution and the true
next token. A loss of `ln(vocab_size)` is the loss of a model that guesses
uniformly, which for 50,257 tokens is about 10.82. Training moves the loss
below that floor.

### 3. Tokens become vectors

`smalllm/model/lm.py` holds two lookup tables:

- `token_embedding_table`: one 128-dimensional vector per vocabulary entry.
- `position_embedding_table`: one 128-dimensional vector per position up to
  512.

The model input is the sum of the two. Positions matter because attention
treats its input as a set; without position vectors, "the dog bit the man"
and "the man bit the dog" would look identical to it.

### 4. Attention is how positions talk to each other

`smalllm/model/attention.py` implements causal self-attention. Each position
produces three vectors from its 128-dim input through three linear
projections: a query, a key, and a value. All heads are computed at once by
projecting to 128 dims and then reshaping to `(batch, 8 heads, T, 16)`,
rather than looping over heads.

The interaction between positions is one matrix product:

```python
wei = q @ k.transpose(-2, -1) * head_dim ** -0.5     # (B, H, T, S)
wei = wei.masked_fill(mask == 0, float("-inf"))      # causal mask
wei = F.softmax(wei, dim=-1)
out = wei @ v                                        # (B, H, T, head_dim)
```

The scaling by `1/sqrt(head_dim)` keeps the dot products from growing with
dimension, which would saturate the softmax and kill the gradient. The mask
is a lower-triangular matrix (`tril`), so position `i` can only look at
positions `0..i`. That is the only thing preventing position 5 from reading
the answer at position 6.

### 5. The MLP is where the model computes

`smalllm/model/mlp.py` is a two-layer feed-forward network that expands 128
dims to 512 and back:

```
Linear(128 -> 512) -> ReLU -> Linear(512 -> 128) -> Dropout
```

Attention moves information between positions. The MLP transforms each
position on its own. GPT-2 uses GELU here; this repository uses ReLU, which
is a deviation from the reference architecture, not a typo.

### 6. Blocks stack, residuals carry

`smalllm/model/transformer.py` wraps attention and the MLP in a pre-norm
residual block:

```python
x = x + self.self_attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

The additions create the residual stream: every block reads from it,
contributes a correction, and passes it on. This is why eight blocks can be
stacked without the gradient vanishing.

After all blocks, `ln_f` normalizes and `lm_head` projects 128 dims to
50,257 logits.

### 7. Where the parameters are

With the defaults (`n_embd=128`, `n_layer=8`, `n_head=8`, `context_size=512`,
`vocab_size=50257`):

| Component | Parameters |
|---|---|
| Token embedding (50,257 x 128) | 6,432,896 |
| Position embedding (512 x 128) | 65,536 |
| 8 transformer blocks (197,888 each) | 1,583,104 |
| Final LayerNorm | 256 |
| Output head (128 x 50,257 + bias) | 6,483,153 |
| Total | 14,564,945 |

Two tables hold 12.9M of the 14.6M parameters, and the embeddings and the
output head are not weight-tied. At this scale, most of the model is
vocabulary, not computation.

## Training

`smalllm/trainer/train.py` runs the loop:

- AdamW with `lr=1e-3`, betas `(0.9, 0.95)`, weight decay `0.1`.
- Warmup for 500 steps from 10% of the learning rate, then cosine decay.
- Gradient clipping at norm 0.5.
- Mixed precision through `torch.autocast`, with a `GradScaler` when running
  on CUDA.
- Every 500 steps, evaluate on the validation split and save
  `checkpoints/best_model.pt` when validation loss improves.

One step processes `batch_size=32` windows of 512 tokens, so `max_iters=5000`
sees about 82M tokens. With `eval_interval=500` there are ten evaluations and
at most ten checkpoints in a run.

The bundled `data/data.txt` is a Project Gutenberg ebook, 277,308 characters
of text. Train on your own file by changing `train_data_path` in
`smalllm/config/config.py`.

## Generation and the KV cache

Generation is the same forward pass repeated. The naive loop in
`LanguageModel.generate` is:

```python
for _ in range(max_new_tokens):
    idx_cond = idx[:, -context_size:]
    logits, _, _ = self(idx_cond)          # full window, every step
    probs = softmax(logits[:, -1, :] / temperature)
    idx = cat([idx, multinomial(probs, 1)], dim=1)
```

At step 300 of generation, this recomputes the keys and values for 300
tokens that are identical to the ones computed at step 299.

### What the cache stores

For each block, the cache keeps the projected `k` and `v` tensors, shaped
`(batch, n_head, S, head_dim)`, where `S` is the number of tokens seen so
far. When a new token arrives, only that token is projected, and its `k` and
`v` are concatenated onto the cache:

```python
if kv_cache is not None:
    k = cat([k_cache, k], dim=2)
    v = cat([v_cache, v], dim=2)
```

The new query still attends over all `S` cached positions. The mask has to
match: it is sliced as `self.tril[:S, :S][-T:, :]` so that the single new
query at row `T-1` may attend to the whole cache.

### The two-phase loop

`LanguageModel.generate(use_kv_cache=True)` runs:

1. **Prefill.** Process the whole prompt at once with `start_pos=0`. This
   fills the cache for all layers and produces the first next token.
2. **Decode.** Feed one token at a time. Each step passes `start_pos=cache_pos`
   so the position embedding picks the right row, and the cache grows by one.
3. **Window roll.** When `cache_pos` reaches `context_size`, the cache has no
   more room. The code rebuilds it from the last `context_size` tokens with a
   fresh prefill. That keeps the answer correct at the cost of one full pass
   per 512 generated tokens.

```
step 0   prefill   project [t0 t1 t2 t3]        cache = 4    emit t4
step 1   decode    project [t4]                 cache = 5    emit t5
step 2   decode    project [t5]                 cache = 6    emit t6
...
step N   roll      project last context_size    cache = 512  rebuild
```

The middle column is what gets sent through the projections at each step. The
past tokens stay in the cache and are never projected again.

### Why it is faster

Without a cache, each generated token pushes the entire window through every
linear layer: the query, key, value projections, the output projection, and
the MLP. That cost grows with context length.

With a cache, those layers run on one token, and only the attention read
over cached keys and values still grows with context. The speedup therefore
grows with context length and with model width.

Both paths must produce identical tokens for a fixed seed, because both call
`multinomial` the same number of times over the same distributions. The
benchmark script checks exactly that with `torch.equal` and prints a warning
if the sequences diverge.

## Benchmark

```sh
python benchmark_kv_cache.py --max_new_tokens 200
python benchmark_kv_cache.py --max_new_tokens 500 --n_embd 768 --n_layer 12 --n_head 12
```

The script builds a randomly initialized model, so no checkpoint is needed.
It fixes the seed before each run, compares outputs, and prints tokens per
second and the speedup ratio.

A run recorded by the repository author on an NVIDIA GTX 1650 with the larger
configuration (`n_embd=768`, `n_layer=12`, `n_head=12`, 500 tokens):

| | Without cache | With cache |
|---|---|---|
| Tokens generated | 500 | 500 |
| Time (seconds) | 28.21 | 6.18 |
| Tokens/sec | 17.72 | 80.91 |
| Speedup | | 4.57x |

These numbers come from one machine and one model size. Run the benchmark
yourself before quoting a speedup for your setup.

## Repository map

| Path | Role |
|---|---|
| `main.py` | CLI with `train` and `generate` subcommands |
| `benchmark_kv_cache.py` | Timed comparison of cached and uncached generation |
| `smalllm/config/config.py` | Dataclass holding every hyperparameter |
| `smalllm/tokenizer/tokenizer.py` | GPT-2 BPE wrapper over `tiktoken` |
| `smalllm/dataset/text_dataset.py` | Sliding-window dataset and dataloaders |
| `smalllm/model/lm.py` | Embeddings, blocks, output head, generation loops |
| `smalllm/model/transformer.py` | One pre-norm residual block |
| `smalllm/model/attention.py` | Causal self-attention with the KV cache |
| `smalllm/model/mlp.py` | Position-wise feed-forward network |
| `smalllm/trainer/train.py` | Optimizer, schedule, eval, checkpointing |
| `smalllm/trainer/utils.py` | Loss curve plotting and an unused eval helper |
| `smalllm/logger.py` | Logging setup |
| `smalllm/dataset/utils.py` | Empty file |

## Configuration

Defaults from `smalllm/config/config.py`:

| Field | Default | Meaning |
|---|---|---|
| `vocab_size` | 50257 | GPT-2 BPE table size |
| `context_size` | 512 | Maximum tokens the model sees |
| `stride` | 1 | Sliding-window step for dataset samples |
| `n_embd` | 128 | Residual stream width |
| `n_head` | 8 | Attention heads, 16 dims each |
| `n_layer` | 8 | Transformer blocks |
| `dropout` | 0.1 | Applied to attention weights and residuals |
| `batch_size` | 32 | Windows per training step |
| `max_iters` | 5000 | Optimizer steps |
| `warmup_steps` | 500 | Linear warmup length |
| `learning_rate` | 1e-3 | Peak learning rate |
| `min_lr` | 5e-4 | Cosine floor |
| `eval_interval` | 500 | Steps between evaluations |
| `eval_iters` | 200 | Used only by the unused `estimate_loss` helper |
| `train_data_path` | `data/data.txt` | Training corpus, relative to the repo root |

## Known issues

These are present in the code as committed. Each one is a small, local fix.

1. `create_data_loaders` tokenizes the corpus, splits the token ids, decodes
   each half back to text, and then `TextDataset` tokenizes again. The round
   trip is redundant and can shift token boundaries at the split.
2. `TextDataset` keeps every window in Python lists of tensors. With
   `stride=1` over a 277 KB corpus that is tens of thousands of small
   tensors held in memory.
3. Generation never stops at the end-of-text token. It always produces
   exactly `max_new_tokens` tokens.
4. `estimate_loss` in `smalllm/trainer/utils.py` is unused, and the trainer
   evaluates over the entire validation loader every 500 steps.

## Further reading

- Vaswani et al., "Attention Is All You Need" (2017), for the transformer
  block.
- Radford et al., "Language Models are Unsupervised Multitask Learners"
  (2019), for the GPT-2 architecture and tokenizer used here.
- Andrej Karpathy's nanoGPT, the direct ancestor of this code. The naming,
  the training loop, and the causal mask all follow it.

## License

MIT. See `LICENSE`.
