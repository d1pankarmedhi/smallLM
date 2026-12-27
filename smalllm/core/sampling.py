"""Logit filtering shared by every decoding strategy."""

import torch
import torch.nn.functional as F


def filter_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Turn raw logits (B, V) into a probability distribution (B, V)."""
    logits = logits / max(temperature, 1e-6)
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k).values[:, [-1]]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        drop = cumulative - probs > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        restored = torch.empty_like(sorted_logits)
        restored.scatter_(1, sorted_idx, sorted_logits)
        logits = restored
    return F.softmax(logits, dim=-1)
