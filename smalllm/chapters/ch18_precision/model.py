"""Chapter 18: speed and memory under the hood.

Chapter 04 with two model-level speed changes. Neither changes the math or the
quality of the model; both change how the same computation is executed:

- Fused qkv projection: the three separate q_proj, k_proj, v_proj linear layers
  are one c_attn matrix of shape (n_embd, 3 * n_embd) that projects x once and
  splits the result into q, k, v along the last dimension. Same parameters, same
  output, one matmul instead of three, so one fused kernel launch per block.
- Activation checkpointing: with cfg.checkpoint_blocks and gradients enabled,
  each block is called through torch.utils.checkpoint.checkpoint. Forward
  activations inside the block are not stored; backward recomputes them.
  Trades about 20-30% more compute for a smaller activation footprint.

Chapter 18 also turns on the harness-level speed settings that live outside the
model code:

- Mixed precision (already on in the harness): autocast runs matmuls in
  float16 on CUDA, about 2x faster on tensor cores and roughly half the
  activation memory, while parameters and optimizer state stay in float32.
- Fused AdamW (fused_adamw=True): a single CUDA kernel updates parameter,
  gradient, and moments in place, avoiding several passes over optimizer state.
  It silently falls back to the standard path when CUDA is unavailable.
- torch.compile (compile=False by default): traces the model to generate fused
  Triton kernels. Left opt-in because it is run with --set compile=True on
  Linux/CUDA and may need Triton on Windows.

Config defaults match chapter 04 except fused_adamw, which defaults to True so
the fused optimizer is used on CUDA.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from smalllm.core.config import TrainConfig


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 512
    n_embd: int = 128
    n_head: int = 8
    n_layer: int = 8
    dropout: float = 0.1
    fused_adamw: bool = True
    checkpoint_blocks: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # One fused projection for q, k, and v: (n_embd, 3 * n_embd).
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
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
        q, k, v = self.c_attn(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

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
            if self.cfg.checkpoint_blocks and torch.is_grad_enabled():
                # Recompute block activations in backward instead of storing
                # them: about 20-30% more compute for a smaller activation
                # footprint.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
