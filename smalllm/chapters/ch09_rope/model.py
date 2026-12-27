"""Chapter 09: rotary position embeddings (RoPE).

Chapter 04 with one change: the learned absolute position embedding table is
removed, and RoPE (Su et al. 2021, "RoFormer") is applied to the query and
key vectors inside each head.

RoPE encodes position by rotating q and k. Each adjacent pair of channels in a
head is treated as a 2D point and rotated by an angle that grows with the
token's position, with a different frequency per pair. Because the dot product
between two rotated vectors depends only on the angle difference, attention
sees relative distance instead of absolute positions. Values are not rotated,
and there is no position embedding table left to learn.

The cos/sin tables are fixed (not parameters) and registered as non-persistent
buffers, so they move with the model but never show up in the parameter count
or the state dict.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 512
    n_embd: int = 128
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1


def build_rope_tables(context_size: int, head_dim: int, base: float = 10000.0):
    """Precompute cos/sin tables of shape (context_size, head_dim // 2).

    Row t holds the rotation angles for position t: one angle per adjacent
    channel pair, with slower frequencies for later pairs.
    """
    assert head_dim % 2 == 0, "RoPE needs an even head_dim"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(context_size).float()
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def rotate_half(x):
    """Rotate adjacent channel pairs: (x0, x1, x2, x3) -> (-x1, x0, -x3, x2)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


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
        # RoPE tables: one angle per adjacent channel pair, one row per position.
        cos, sin = build_rope_tables(cfg.context_size, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def apply_rope(self, x):
        """Rotate q or k of shape (B, n_head, T, head_dim) by position."""
        T = x.size(-2)
        # Repeat each angle twice so it lines up with its adjacent channel pair.
        cos = self.rope_cos[:T].repeat_interleave(2, dim=-1).to(dtype=x.dtype)
        sin = self.rope_sin[:T].repeat_interleave(2, dim=-1).to(dtype=x.dtype)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return x * cos + rotate_half(x) * sin

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Position enters through q and k only; v is untouched.
        q = self.apply_rope(q)
        k = self.apply_rope(k)

        wei = q @ k.transpose(-2, -1) * self.head_dim**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = self.attn_dropout(F.softmax(wei, dim=-1))
        out = wei @ v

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

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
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

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.context_size:
            raise ValueError(f"sequence length {T} exceeds context_size {self.cfg.context_size}")
        # No position embedding table: position is handled by RoPE in attention.
        x = self.token_embedding(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
