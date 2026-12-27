"""Chapter 26: decoding strategies.

Same transformer as chapter 04 (untied embedding and output head, 14,564,945
parameters). The one change is that the model owns its generate() method, so
the sampling loop and its knobs live in the chapter instead of the harness.

The model itself is unchanged: the logits are fixed, and how you turn them
into tokens is a choice. The knobs:

- temperature: share logits by T before softmax. T = 1.0 samples from the
  model as trained; T < 1 sharpens toward the mode; T > 1 flattens toward
  noise. T = 0.0 is greedy decoding: take the argmax every step, no
  multinomial draw, and the result is deterministic.
- top_k: keep only the k highest-scoring logits and sample from those, so
  the long tail is never drawn.
- top_p (nucleus): keep the smallest set of tokens whose probabilities sum
  to at least p, adapting the cutoff to how peaked the distribution is.
- repetition_penalty: divide logits of tokens already present in the row by
  the penalty (multiply negative logits by it), so tokens the model has
  already used become less likely. 1.0 disables it.
- eos_id: stop early once every row has generated the end token.

The loop uses torch.no_grad() and re-runs the full context window on every
step, like the chapter 04 harness loop. Filtering of temperature, top_k and
top_p is delegated to smalllm.core.sampling.filter_logits; the repetition
penalty is applied inline to the logits before filter_logits.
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

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_id=None,
        repetition_penalty=1.0,
    ):
        self.eval()
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.context_size:]
            logits, _ = self(window)
            logits = logits[:, -1, :]

            if repetition_penalty != 1.0:
                for row in range(idx.size(0)):
                    seen = torch.unique(idx[row])
                    row_logits = logits[row, seen]
                    logits[row, seen] = torch.where(
                        row_logits > 0, row_logits / repetition_penalty, row_logits * repetition_penalty
                    )

            if temperature == 0.0:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = filter_logits(logits, temperature, top_k, top_p)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, idx_next], dim=1)
            if eos_id is not None and bool((idx_next == eos_id).all()):
                break
        return idx


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
