"""Held-out evaluation: cross entropy and bits per byte on contiguous chunks.

Chunks do not overlap, so the score is not inflated by copies of the same
tokens, and the chunk starts are spread evenly across the validation slice.
"""

import math

import torch

from smalllm.core.metrics import bpb_from_nats, uniform_bpb


@torch.no_grad()
def eval_bpb(
    model,
    tokens: torch.Tensor,
    context_size: int,
    bytes_per_token: float,
    device: torch.device,
    vocab_size: int,
    max_chunks: int = 64,
    batch_size: int = 32,
) -> dict:
    was_training = model.training
    model.eval()

    available = max(1, (len(tokens) - 1) // context_size)
    n_chunks = min(max_chunks, available)
    starts = torch.linspace(0, len(tokens) - context_size - 1, n_chunks).long()
    offsets = torch.arange(context_size)

    total_nats = 0.0
    total_tokens = 0
    for i in range(0, n_chunks, batch_size):
        s = starts[i : i + batch_size]
        idx = s[:, None] + offsets[None, :]
        x = tokens[idx].to(device)
        y = tokens[idx + 1].to(device)
        _, loss = model(x, y)
        total_nats += loss.item() * y.numel()
        total_tokens += y.numel()

    if was_training:
        model.train()

    nats = total_nats / total_tokens
    return {
        "bpb": bpb_from_nats(nats, bytes_per_token),
        "nats_per_token": nats,
        "perplexity": math.exp(nats),
        "uniform_bpb": uniform_bpb(vocab_size, bytes_per_token),
        "chunks": n_chunks,
        "tokens": total_tokens,
    }
