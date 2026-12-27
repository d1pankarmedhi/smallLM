"""Chapter 15: the modern tiny stack.

Chapter 04 with all six changes combined, the LLaMA-style tiny model. Every
piece is here because it won or tied in its own chapter, and they compose
without stepping on each other:

- Tied embedding and head (chapter 05): the output head has no bias and shares
  its weight matrix with the token embedding, which removes a vocab_size x
  n_embd matrix and regularizes rare tokens.
- RMSNorm (chapter 06): every normalization layer drops the mean subtraction
  and the bias and only rescales by the root mean square, keeping a learned
  per-dimension weight.
- F.scaled_dot_product_attention (chapter 07): the attention block calls the
  fused kernel with is_causal=True instead of materializing the (B, heads, T,
  T) score matrix by hand.
- SwiGLU (chapter 08): the 4x ReLU feed-forward network becomes
  down(silu(gate(x)) * up(x)) with bias-free projections and hidden width
  round_up_8(8 * n_embd / 3), matched to the 4x ReLU parameter count.
- RoPE (chapter 09): the learned position embedding table is gone. Position is
  encoded by rotating each channel pair of q and k by an angle that grows with
  the token's position, so attention sees relative distance. Values are not
  rotated.
- GQA (chapter 11): attention has n_head query heads but only n_kv_head
  key/value heads, so groups of query heads share one key/value head. The key
  and value projections are smaller and the inference KV cache shrinks by
  n_head / n_kv_head, here a factor of 4.

Chapter 15 is the first cumulative chapter: its delta against chapter 04 is
the sum of chapters 05, 06, 07, 08, 09, and 11, with nothing new added on top.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from smalllm.core.config import TrainConfig


def swiglu_hidden(n_embd: int) -> int:
    """Hidden width for SwiGLU matched to a 4x ReLU MLP: round_up_8(8 * n_embd / 3)."""
    raw = (8 * n_embd + 2) // 3
    return ((raw + 7) // 8) * 8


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


@dataclass
class Config(TrainConfig):
    vocab_size: int = 50257
    context_size: int = 512
    n_embd: int = 128
    n_head: int = 8
    n_kv_head: int = 2
    n_layer: int = 8
    dropout: float = 0.1


class RMSNorm(nn.Module):
    """y = x * rsqrt(mean(x^2) + eps) * weight, with no mean subtraction and no bias.

    eps is 1e-6, matching the Llama/Gemma convention. The reduction is done in
    float32 so it stays stable under autocast.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        scale = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * scale * self.weight).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        assert cfg.n_head % cfg.n_kv_head == 0
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # Query projections keep one head per query head: (n_head * head_dim = n_embd).
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        # Key/value projections have only n_kv_head heads, so they are smaller by
        # n_head / n_kv_head and the KV cache shrinks by the same ratio.
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # RoPE tables: one angle per adjacent channel pair, one row per position.
        # Non-persistent buffers, so they move with the model but stay out of
        # the parameter count and the state dict.
        cos, sin = build_rope_tables(cfg.context_size, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # No tril buffer: is_causal=True builds the causal mask inside the
        # fused attention kernel.

    def apply_rope(self, x):
        """Rotate q or k of shape (B, heads, T, head_dim) by position.

        heads is n_head for q and n_kv_head for k; the same cos/sin per
        position and head_dim is used for both.
        """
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
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Position enters through q and k only; v is untouched. q has n_head
        # heads, k has n_kv_head, and both rotate with the same angles.
        q = self.apply_rope(q)
        k = self.apply_rope(k)

        # Repeat each key/value head across its group of query heads, giving
        # (B, n_head, T, head_dim) so the attention math is unchanged.
        repeats = self.n_head // self.n_kv_head
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)

        # dropout_p must be 0.0 in eval mode; F.scaled_dot_product_attention
        # rejects a nonzero value there.
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))


class SwiGLU(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.hidden = swiglu_hidden(cfg.n_embd)
        self.gate = nn.Linear(cfg.n_embd, self.hidden, bias=False)
        self.up = nn.Linear(cfg.n_embd, self.hidden, bias=False)
        self.down = nn.Linear(self.hidden, cfg.n_embd, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # No position embedding table: position is handled by RoPE in attention.
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        # No head bias; the head reuses the embedding matrix.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # Tie after init so both names refer to the same Parameter. This drops
        # a vocab_size x n_embd matrix from the parameter count and regularizes
        # rare tokens, whose input and output vectors now train together.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.cfg.context_size:
            raise ValueError(f"sequence length {T} exceeds context_size {self.cfg.context_size}")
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
