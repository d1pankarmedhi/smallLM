"""Chapter 10: ALiBi attention biases.

Chapter 04 with one change: learned position embeddings are removed and
ALiBi (Press et al. 2022, "Train Short, Test Long") is added to the
attention scores. In each attention head h, a penalty proportional to the
distance between query i and key j is added before masking and softmax:

    bias[i, j] = -m_h * (i - j)   for j <= i

with a per-head slope m_h = 2 ** (-(8 / n_head) * (h + 1)). For n_head = 8
the slopes are 2^-1, 2^-2, ..., 2^-8. The bias is not a learned table; it
is a fixed prior, and because it depends only on relative distance rather
than absolute position it can extrapolate past the training length.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig


def alibi_slopes(n_head: int) -> torch.Tensor:
    """Per-head slopes m_h = 2 ** (-(8 / n_head) * (h + 1))."""
    h = torch.arange(1, n_head + 1, dtype=torch.float32)
    return torch.pow(2.0, -(8.0 / n_head) * h)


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
        slopes = alibi_slopes(cfg.n_head)
        positions = torch.arange(cfg.context_size, dtype=torch.float32)
        distance = positions[:, None] - positions[None, :]
        bias = -slopes[:, None, None] * distance[None, :, :]
        # Zero only the future side (j > i, distance < 0); the tril mask below
        # overwrites it with -inf. Causal entries keep the negative penalty.
        bias = bias.masked_fill(distance[None, :, :] < 0, 0.0)
        self.register_buffer(
            "alibi_bias",
            bias.unsqueeze(0),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        wei = q @ k.transpose(-2, -1) * self.head_dim**-0.5
        wei = wei + self.alibi_bias[:, :, :T, :T]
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
        # No learned position table: positions enter only through ALiBi bias.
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
