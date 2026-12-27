"""Generation for chapters that do not bring their own decoding loop.

A chapter model can implement
generate(idx, max_new_tokens, temperature, top_k, top_p, eos_id)
(for example to use a KV cache). If it does not, this naive loop runs the
full context through the model once per token.
"""

import torch

from smalllm.core.sampling import filter_logits


@torch.no_grad()
def generate_naive(
    model,
    idx: torch.Tensor,
    context_size: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
) -> torch.Tensor:
    model.eval()
    for _ in range(max_new_tokens):
        window = idx[:, -context_size:]
        logits, _ = model(window)
        probs = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, idx_next], dim=1)
        if eos_id is not None and bool((idx_next == eos_id).all()):
            break
    return idx


@torch.no_grad()
def generate(model, idx: torch.Tensor, context_size: int, max_new_tokens: int, **kwargs) -> torch.Tensor:
    """Prefer the model's own generate() when it defines one."""
    if hasattr(model, "generate"):
        return model.generate(idx, max_new_tokens=max_new_tokens, **kwargs)
    return generate_naive(model, idx, context_size, max_new_tokens, **kwargs)
