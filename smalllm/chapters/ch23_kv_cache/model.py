"""Chapter 23: the KV cache.

Same modules and parameter names as chapter 04. Attention accepts an optional
per-layer cache of past keys and values. During generation only the newest
token is projected; cached keys and values are reused, so each decode step
costs one token of compute instead of a full context window.

Cache adds no parameters: the stored tensors are activations, not weights.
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

    def forward(self, x, kv_cache=None):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)

        # Keys cover the S positions in the cache (past plus new). Queries
        # only cover the last T positions, so the causal mask rows must be
        # the last T rows of the S x S triangle: tril[:S, :S][-T:, :].
        # A query at position S - T + i may attend to keys 0 .. S - T + i.
        S = k.shape[2]
        mask = self.tril[:S, :S][-T:, :].view(1, 1, T, S)
        wei = q @ k.transpose(-2, -1) * self.head_dim**-0.5
        wei = wei.masked_fill(mask == 0, float("-inf"))
        wei = self.attn_dropout(F.softmax(wei, dim=-1))
        out = wei @ v

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out)), new_cache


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

    def forward(self, x, kv_cache=None):
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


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
            x, _ = block(x, kv_cache=None)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def forward_with_cache(self, idx, kv_cache=None, start_pos=0):
        """Run idx at absolute positions start_pos .. start_pos + T - 1.

        With a cache only the newest token is passed and the cached keys and
        values hold the earlier positions. The position embedding uses
        start_pos instead of 0 because the token's place in the context is
        the absolute offset, not its index inside this call.
        """
        B, T = idx.shape
        if start_pos < 0 or start_pos + T > self.cfg.context_size:
            raise ValueError(
                f"positions {start_pos}..{start_pos + T} exceed context_size {self.cfg.context_size}"
            )
        positions = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        caches = [None] * len(self.blocks) if kv_cache is None else kv_cache
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            x, new_cache = block(x, kv_cache=cache)
            new_caches.append(new_cache)
        logits = self.lm_head(self.ln_f(x))
        return logits, new_caches

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_id: int | None = None,
    ):
        context_size = self.cfg.context_size
        if max_new_tokens <= 0:
            return idx

        # Prefill the prompt window from position 0. If the prompt is longer
        # than the context, keep only its last context_size tokens for the
        # model while still appending generated tokens to the full idx.
        window = idx[:, -context_size:]
        logits, kv_cache = self.forward_with_cache(window, kv_cache=None, start_pos=0)
        cache_pos = window.shape[1]

        for step in range(max_new_tokens):
            probs = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)

            if eos_id is not None and bool((idx_next == eos_id).all()):
                break
            if step == max_new_tokens - 1:
                break

            if cache_pos >= context_size:
                # Window roll: the cache cannot grow past context_size, so
                # rebuild it from the newest context_size tokens and reset
                # positions to 0 with cache_pos = context_size.
                window = idx[:, -context_size:]
                logits, kv_cache = self.forward_with_cache(window, kv_cache=None, start_pos=0)
                cache_pos = window.shape[1]
            else:
                logits, kv_cache = self.forward_with_cache(
                    idx_next, kv_cache=kv_cache, start_pos=cache_pos
                )
                cache_pos += 1

        return idx


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
