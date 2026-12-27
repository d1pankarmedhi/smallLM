"""Chapter 22: dropout and weight decay.

Same model code as chapter 04 (dropout and weight decay are already wired
into the baseline and the shared harness), so there is no run.py here. The
chapter is a sweep of two regularizers over config overrides:

    dropout: the fraction of attention weights, residual outputs and MLP
    activations zeroed at random during training, so the model cannot lean
    on any single unit or edge. Zero at evaluation time.

    weight_decay: the pull toward zero that AdamW applies to weights each
    step, discouraging large parameters and the sharp fits they allow.

Both trade training loss for validation loss when the corpus is small enough
to overfit. The rows of the chapter table come from these commands, not from
this file:

    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set dropout=0.0
    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set dropout=0.1
    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set dropout=0.3
    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set weight_decay=0.0
    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set weight_decay=0.1
    python -m smalllm.core.train --chapter ch22_regularization --seed 1337 --set weight_decay=0.3

Run each over several seeds with the aggregator if you want error bars:

    python scripts/run_chapters.py --chapters ch22_regularization --seeds 1,2,3 --set dropout=0.0

Each run writes results/ch22_regularization_seed<seed>.json with its measured
val BPB; nothing is trained and no numbers are stored in this chapter.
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

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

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

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.context_size:
            raise ValueError(f"sequence length {T} exceeds context_size {self.cfg.context_size}")
        positions = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
