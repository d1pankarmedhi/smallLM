"""Chapter 29: batched generation with per-row stopping.

Same transformer as chapter 04 (untied embedding and output head, 14,564,945
parameters). The one change is that the model owns a generate() method which
decodes a batch of B rows at once, as in the chapter 04 harness loop, but with
each row carrying its own finished flag.

Why batching helps on a GPU: a single decode step is dominated by reading the
weights, not by the arithmetic. The multiply-adds per weight are tiny, and the
memory bus is the bottleneck. Running B rows through the model at once reads
the weights once and reuses them B times, so the extra rows cost almost no
additional weight traffic. The same work spread over B separate calls pays the
weight reads B times.

Latency versus throughput: batching does not make any single sequence finish
sooner. It raises throughput, the number of sequences completed per second,
because the GPU is kept busy instead of sitting in the weight-read gap. The
first token still waits for one full pass of the model, and every step still
waits for one full pass, just for B rows instead of one.

Why rows finish at different times: some sequences emit the end-of-text token
early and some keep going. A batch cannot shrink while it is running, so a
finished row stays in the batch but its token is frozen by re-appending the
end token, and the sampling output for that row is ignored. The loop stops
when every row has finished, or when max_new_tokens is reached.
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
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_id=None):
        self.eval()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            window = idx[:, -self.cfg.context_size:]
            logits, _ = self(window)
            logits = logits[:, -1, :]

            if temperature == 0.0:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = filter_logits(logits, temperature, top_k, top_p)
                idx_next = torch.multinomial(probs, num_samples=1)

            if eos_id is not None:
                # Finished rows re-append the end token so their prefix stays
                # fixed while the remaining rows keep decoding.
                done = finished.unsqueeze(1)
                idx_next = idx_next.masked_fill(done, eos_id)
                finished = finished | (idx_next.squeeze(1) == eos_id)

            idx = torch.cat([idx, idx_next], dim=1)
            if eos_id is not None and bool(finished.all()):
                break
        return idx


def build_model(cfg: Config) -> LanguageModel:
    return LanguageModel(cfg)
