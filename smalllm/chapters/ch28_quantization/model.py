"""Chapter 28: post-training weight-only quantization.

Chapter 04 with one addition: QuantizedLinear stores a linear layer's weight
as int8 (or int4-range values kept in an int8 tensor) with one float32 absmax
scale per output row, and dequantizes the weight inside forward. There is no
training and no calibration: take a finished float32 checkpoint, swap the
nn.Linear layers inside the transformer blocks for QuantizedLinear, and see
what the quantized model still scores.

Only the layers inside the blocks (attention projections and MLP) are
quantized. The token and position embeddings and the output head stay in
float32, so the table in run.py shows exactly how much of this model's bytes
actually live in the blocks it can quantize.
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


class QuantizedLinear(nn.Module):
    """Linear layer with symmetric per-output-row weight-only quantization.

    Weight shape is (out_features, in_features). Each row is scaled by its own
    absmax divided by qmax, where qmax is 127 for 8 bits and 7 for 4 bits, and
    rounded to the nearest integer. The quantized values live in an int8
    buffer; for bits=4 they stay in the range [-7, 7]. The scale is float32,
    one value per output row, and the bias (if any) stays float32.
    """

    def __init__(self, linear: nn.Linear, bits: int = 8):
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"bits must be 4 or 8, got {bits}")
        self.bits = bits
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        qmax = (1 << (bits - 1)) - 1
        weight = linear.weight.detach().to(torch.float32)
        row_absmax = weight.abs().amax(dim=1).clamp(min=1e-8)
        scale = row_absmax / qmax
        qweight = torch.round(weight / scale[:, None]).clamp(-qmax, qmax).to(torch.int8)

        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    def dequantized_weight(self) -> torch.Tensor:
        return self.qweight.to(torch.float32) * self.scale[:, None]

    def forward(self, x):
        weight = self.qweight.to(dtype=x.dtype) * self.scale.to(dtype=x.dtype)[:, None]
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


def _replace_linears(module: nn.Module, bits: int):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, QuantizedLinear(child, bits))
        elif not isinstance(child, QuantizedLinear):
            _replace_linears(child, bits)


def quantize_model(model: nn.Module, bits: int = 8) -> nn.Module:
    """Swap every nn.Linear inside the transformer blocks for QuantizedLinear.

    Embeddings, LayerNorm, and the output head stay in float32. The model is
    modified in place and returned. Works on any model with a `blocks`
    ModuleList, including chapter 04's LanguageModel.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    for block in model.blocks:
        _replace_linears(block, bits)
    return model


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
