"""Chapter 27: prompt-lookup speculative decoding.

Chapter 04 with a speculative generate(). The transformer body and the
parameters are unchanged. Instead of running the model once per new token,
generation guesses a short draft of upcoming tokens and verifies the whole
draft in one forward pass.

Where the draft comes from: a prompt lookup. Look at the last few tokens of
the row (try suffix lengths 3, 2, and 1) and find the longest suffix that
also occurred earlier in the same row. The tokens that followed that earlier
occurrence are a cheap proposal for what comes next, up to k = 5 tokens.
This costs no model work, and it is most useful on repetitive text, where
the same n-gram keeps recurring.

Why it is lossless under greedy decoding: the draft is only a proposal. Each
forward pass runs the real model over the current window with the whole
draft appended, so the logits at every drafted position are exactly the
model's own predictions for that prefix. Walk the draft and compare the
model's argmax with the drafted token at each position. Keep the matching
prefix, and at the first position where argmax disagrees with the draft,
reject that token and everything after it, and use the argmax token instead.
If every drafted token matches, also append one bonus token from the last
position's argmax. Every token appended is therefore the same token the
naive greedy loop would have picked, so the output is identical. When the
model agrees often, one forward pass accepts several tokens and generation
is faster; the acceptance rate (accepted / proposed) is the share of draft
tokens the model confirms.

Two limits are worth stating. Drafting happens only while the context window
has room for the draft, so the prefix seen by the model matches the baseline
at every verified position; once the window is full the loop advances one
token per forward pass. And the lossless guarantee is for greedy decoding
(temperature <= 0). For temperature > 0 the chapter falls back to plain
sampling, because a single sampled draft does not preserve the target
distribution; extending speculation to sampling needs multiple drafts per
step (Leviathan et al. 2023). self.last_stats records proposed, accepted,
and forwards for the last generate() call.

"""  # noqa: E501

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
    DRAFT_TOKENS = 5
    SUFFIX_LENGTHS = (3, 2, 1)

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.context_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)
        self.last_stats = {"proposed": 0, "accepted": 0, "forwards": 0}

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

    def _propose_draft(self, tokens, max_draft):
        """Look up the last suffix earlier in the row and return what followed."""
        n = len(tokens)
        if max_draft <= 0 or n < 2:
            return []
        for suffix_len in self.SUFFIX_LENGTHS:
            if n < suffix_len + 1:
                continue
            suffix = tokens[-suffix_len:]
            # Search from the most recent earlier start, allowing overlap.
            for start in range(n - suffix_len - 1, -1, -1):
                if tokens[start : start + suffix_len] == suffix:
                    draft = tokens[start + suffix_len : start + suffix_len + max_draft]
                    if draft:
                        return draft
        return []

    def _generate_greedy_row(self, row, max_new_tokens, eos_id, stats):
        device = row.device
        tokens = row.tolist()
        prompt_len = len(tokens)

        while len(tokens) - prompt_len < max_new_tokens:
            remaining = max_new_tokens - (len(tokens) - prompt_len)
            room = max(0, self.cfg.context_size - len(tokens))
            max_draft = min(self.DRAFT_TOKENS, remaining, room)
            draft = self._propose_draft(tokens, max_draft)
            stats["proposed"] += len(draft)

            if draft:
                input_tokens = tokens + draft
            else:
                input_tokens = tokens[-self.cfg.context_size :]

            x = torch.tensor([input_tokens], dtype=torch.long, device=device)
            logits, _ = self(x)
            stats["forwards"] += 1
            base = len(input_tokens) - len(draft) - 1

            new_tokens = []
            if draft:
                accepted = 0
                for j, token in enumerate(draft):
                    pred = int(logits[0, base + j].argmax())
                    if pred == token:
                        accepted += 1
                        new_tokens.append(token)
                        if eos_id is not None and token == eos_id:
                            break
                    else:
                        new_tokens.append(pred)
                        break
                else:
                    bonus = int(logits[0, base + len(draft)].argmax())
                    new_tokens.append(bonus)
                stats["accepted"] += accepted
            else:
                pred = int(logits[0, base].argmax())
                new_tokens.append(pred)

            take = new_tokens[:remaining]
            tokens.extend(take)
            if eos_id is not None and take and take[-1] == eos_id:
                break

        return torch.tensor(tokens, dtype=torch.long, device=device)

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_id=None,
    ):
        """Greedy speculative decoding for temperature <= 0, plain sampling above."""
        was_training = self.training
        self.eval()
        self.last_stats = {"proposed": 0, "accepted": 0, "forwards": 0}
        stats = self.last_stats
        try:
            if temperature > 0:
                for _ in range(max_new_tokens):
                    window = idx[:, -self.cfg.context_size :]
                    logits, _ = self(window)
                    stats["forwards"] += 1
                    probs = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
                    idx_next = torch.multinomial(probs, num_samples=1)
                    idx = torch.cat([idx, idx_next], dim=1)
                    if eos_id is not None and bool((idx_next == eos_id).all()):
                        break
                return idx

            rows = [
                self._generate_greedy_row(row, max_new_tokens, eos_id, stats)
                for row in idx
            ]
            max_len = max(row.size(0) for row in rows)
            if any(row.size(0) != max_len for row in rows):
                pad_id = eos_id if eos_id is not None else 0
                padded = [
                    torch.cat([row, torch.full((max_len - row.size(0),), pad_id, dtype=row.dtype, device=row.device)])
                    if row.size(0) < max_len
                    else row
                    for row in rows
                ]
                rows = padded
            return torch.stack(rows, dim=0)
        finally:
            self.train(was_training)


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
