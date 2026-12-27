"""Chapter 02: the feed-forward (attention-free) language model.

This is the pre-transformer neural language model of Bengio et al. (2003).
It looks at the last `context_size` tokens, embeds each one, concatenates the
embeddings in a fixed order into one vector, and runs that vector through a
two-layer MLP to score the next token.

There is no attention and no per-position reuse: the window is one flat
vector, so the model can only predict from a fixed, hard cut-off of history
and must learn each position's slot separately. That limit is the lesson of
this chapter, and it is what chapter 04's transformer removes.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 64
    n_embd: int = 64
    hidden: int = 208
    dropout: float = 0.1


class MLPLanguageModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        # The GPT-2 tokenizer's end-of-text id, which also serves as the pad
        # token when a sequence is shorter than context_size.
        self.pad_id = cfg.vocab_size - 1
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.embed_dropout = nn.Dropout(cfg.dropout)
        self.fc1 = nn.Linear(cfg.context_size * cfg.n_embd, cfg.hidden)
        self.fc2 = nn.Linear(cfg.hidden, cfg.vocab_size)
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
        C = self.cfg.context_size
        if T > C:
            raise ValueError(f"sequence length {T} exceeds context_size {C}")

        # For each position t we need the C tokens ending at t, so the model
        # predicts the token after it. Left-pad with C - 1 pad tokens: the
        # positions near the start of the sequence then see pads where their
        # history is missing. The padded tensor has T + C - 1 tokens.
        pad = torch.full((B, C - 1), self.pad_id, dtype=idx.dtype, device=idx.device)
        padded = torch.cat([pad, idx], dim=1)                   # (B, T + C - 1)

        # Embed every token once: (B, T + C - 1) -> (B, T + C - 1, n_embd).
        emb = self.token_embedding(padded)

        # Slide a window of C positions over the sequence. Each position t
        # gets its own C embeddings in fixed order: (B, T, C, n_embd).
        windows = emb.unfold(1, C, 1)

        # Concatenate the C embeddings into one flat vector per position:
        # (B, T, C, n_embd) -> (B * T, C * n_embd).
        flat = windows.reshape(B * T, C * self.cfg.n_embd)
        flat = self.embed_dropout(flat)

        # Two-layer MLP: flat window -> hidden (ReLU) -> vocabulary scores.
        hidden = F.relu(self.fc1(flat))                         # (B * T, hidden)
        logits = self.fc2(hidden)                               # (B * T, vocab_size)
        logits = logits.view(B, T, self.cfg.vocab_size)         # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1))
        return logits, loss


def build_model(cfg: Config) -> MLPLanguageModel:
    return MLPLanguageModel(cfg)
