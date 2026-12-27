"""Chapter 03: the first attention model, one causal head.

Chapter 02 concatenated fixed positions into an MLP, so every token saw the
same fixed slots. Here each position forms a query and a key, their dot
product decides how much each earlier position contributes, and the output is
a weighted mix of value vectors. The weights depend on the content, not just
on the slot index.

Deliberately plain so the gap to chapter 04 stays visible: one head (no head
split), no residual path, no LayerNorm, no feed-forward block. Token plus
learned position embeddings, one causal attention mix, then a linear head
over the vocabulary.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 128
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """Single-head causal attention over (B, T, C) embeddings."""

    def __init__(self, cfg: Config):
        super().__init__()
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

    def forward(self, x):
        B, T, C = x.shape
        # Q, K, V: (B, T, C), one head, so no head dimension to split off.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # scores: (B, T, T), score[b, i, j] is how much position i attends to j.
        scores = q @ k.transpose(-2, -1) * C**-0.5
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # weights: (B, T, T), each row sums to 1 over positions j <= i.
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        # out: (B, T, C), a weighted mix of the value vectors for each position.
        out = weights @ v
        return self.resid_dropout(self.out_proj(out))


class LanguageModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.context_size, cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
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
        positions = torch.arange(T, device=idx.device)
        # (B, T, C): token meaning plus where it sits, no norm or residual yet.
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.attn(x)
        # logits: (B, T, vocab_size), one distribution per position.
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
