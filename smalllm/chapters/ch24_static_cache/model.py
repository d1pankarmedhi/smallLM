"""Chapter 24: static preallocated KV cache.

Same model and weights as chapter 23. The only change is the cache layout.
Chapter 23 grows the cache with torch.cat on every decode step, so each step
allocates a new tensor and copies the whole history into it. Here generate()
allocates one fixed buffer per layer, shaped
(B, n_head, context_size, head_dim), and each step writes the new k/v in
place at position cache_pos with an explicit slice assignment. Attention
reads the buffer, treats the first S = cache_pos + T slots as valid, and
masks every position at or past S with -inf before softmax, so unused slots
never contribute.

Two reasons this matters:

1. No per-step copying. The cache never moves or reallocates; the write is
   one slice store per layer instead of an allocation plus a full copy.
2. Fixed tensor shapes. The buffer size is context_size no matter how many
   tokens have been generated, so every decode step runs on identical tensor
   shapes. That is what CUDA graph capture needs later: a graph records one
   fixed sequence of kernels and can replay it only when the shapes match.

Generation is wrapped in torch.inference_mode() instead of torch.no_grad(),
which drops autograd view and version bookkeeping on the buffers.

The window roll is unchanged: when the buffer is full, re-prefill the last
context_size tokens and reset the position.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig
from smalllm.core.sampling import filter_logits


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 512
    n_embd: int = 128
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(cfg.context_size, cfg.context_size)).bool(),
            persistent=False,
        )

    def attention_from_cache(self, q, k_buf, v_buf, length):
        # q is (B, n_head, T, head_dim); k_buf and v_buf are the fixed
        # (B, n_head, context_size, head_dim) buffers. length is S, the
        # number of valid slots: cache_pos + T.
        B, H, T, D = q.shape
        L = k_buf.size(2)
        wei = q @ k_buf.transpose(-2, -1) * self.head_dim**-0.5
        # Causal mask on the first `length` slots; every slot at or past
        # `length` stays False and is filled with -inf, so unused buffer
        # entries never contribute to the softmax.
        valid = torch.zeros(T, L, dtype=torch.bool, device=q.device)
        valid[:, :length] = self.tril[length - T : length, :length].bool()
        wei = wei.masked_fill(~valid, float("-inf"))
        wei = self.attn_dropout(F.softmax(wei, dim=-1))
        return wei @ v_buf

    def forward(self, x, cache=None, pos=0):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if cache is None:
            wei = q @ k.transpose(-2, -1) * self.head_dim**-0.5
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
            wei = self.attn_dropout(F.softmax(wei, dim=-1))
            out = wei @ v
        else:
            k_buf, v_buf = cache
            # In-place slice write: no new allocation, no copy of the history.
            k_buf[:, :, pos : pos + T, :] = k
            v_buf[:, :, pos : pos + T, :] = v
            out = self.attention_from_cache(q, k_buf, v_buf, pos + T)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cache=None, pos=0):
        x = x + self.attn(self.ln1(x), cache=cache, pos=pos)
        x = x + self.mlp(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.context_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, caches=None, pos=0):
        B, T = idx.shape
        if pos + T > self.cfg.context_size:
            raise ValueError(
                f"sequence length {pos + T} exceeds context_size {self.cfg.context_size}"
            )
        positions = torch.arange(pos, pos + T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        for i, block in enumerate(self.blocks):
            cache = caches[i] if caches is not None else None
            x = block(x, cache=cache, pos=pos)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_id=None,
    ):
        self.eval()
        if max_new_tokens <= 0:
            return idx

        ctx = self.cfg.context_size
        B = idx.shape[0]
        dtype = self.token_embedding.weight.dtype
        # Allocate the fixed buffers once, one pair per layer. Their shape
        # never changes, which is what CUDA graph capture needs later.
        caches = [
            (
                torch.zeros(B, self.cfg.n_head, ctx, self.cfg.n_embd // self.cfg.n_head,
                            device=idx.device, dtype=dtype),
                torch.zeros(B, self.cfg.n_head, ctx, self.cfg.n_embd // self.cfg.n_head,
                            device=idx.device, dtype=dtype),
            )
            for _ in self.blocks
        ]

        # Prefill: write the prompt into slots 0..T-1 and emit the first token.
        idx_cond = idx[:, -ctx:]
        logits, _ = self(idx_cond, caches=caches, pos=0)
        probs = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, idx_next], dim=1)
        cache_pos = idx_cond.shape[1]
        if eos_id is not None and bool((idx_next == eos_id).all()):
            return idx

        for _ in range(max_new_tokens - 1):
            if cache_pos >= ctx:
                # Window roll: rebuild the full buffer from the last
                # context_size tokens and reset the position.
                idx_cond = idx[:, -ctx:]
                logits, _ = self(idx_cond, caches=caches, pos=0)
                cache_pos = idx_cond.shape[1]
            else:
                # Decode: one token, written in place at cache_pos.
                logits, _ = self(idx_next, caches=caches, pos=cache_pos)
                cache_pos += 1

            probs = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
            if eos_id is not None and bool((idx_next == eos_id).all()):
                break

        return idx


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
