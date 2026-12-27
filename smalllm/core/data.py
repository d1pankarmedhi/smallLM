"""Corpus loading, the train/val split, and on-the-fly window batching.

Windows are sliced from one token tensor at sample time. Nothing is
materialized per window, so startup is seconds and memory is the corpus
itself.
"""

import os

import torch

from smalllm.core.tokenizer import Tokenizer


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def tokenize_cached(text: str, path: str, tokenizer: Tokenizer, cache_dir: str) -> torch.Tensor:
    """Tokenize once, cache the id tensor next to the data directory."""
    os.makedirs(cache_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    name = f"{stem}-{len(text)}-{tokenizer.encoding_name}-{tokenizer.vocab_size}.pt"
    cache = os.path.join(cache_dir, name)
    if os.path.exists(cache):
        return torch.load(cache)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    torch.save(ids, cache)
    return ids


class Corpus:
    """The tokenized corpus with a contiguous held-out validation slice."""

    def __init__(
        self,
        path: str,
        tokenizer: Tokenizer,
        val_frac: float = 0.05,
        cache_dir: str = "data/cache",
    ):
        self.path = path
        self.ids = tokenize_cached(read_text(path), path, tokenizer, cache_dir)
        n = len(self.ids)
        n_val = max(1, int(n * val_frac))
        self.train = self.ids[: n - n_val]
        self.val = self.ids[n - n_val :]
        # Bytes per token is measured on the held-out slice itself, so BPB
        # does not depend on how the rest of the corpus tokenizes.
        self.val_bytes = len(tokenizer.decode(self.val.tolist()).encode("utf-8"))
        self.bytes_per_token = self.val_bytes / len(self.val)

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_val(self) -> int:
        return len(self.val)


class Batcher:
    """Random windows from the training tokens: (x, y) with y shifted by one."""

    def __init__(self, tokens: torch.Tensor, context_size: int, batch_size: int, seed: int):
        if len(tokens) < context_size + 1:
            raise ValueError("corpus is shorter than one context window")
        self.tokens = tokens
        self.context_size = context_size
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self.offsets = torch.arange(context_size)

    def next(self, device: torch.device):
        max_start = len(self.tokens) - self.context_size - 1
        starts = torch.randint(0, max_start, (self.batch_size,), generator=self.gen)
        idx = starts[:, None] + self.offsets[None, :]
        x = self.tokens[idx].to(device)
        y = self.tokens[idx + 1].to(device)
        return x, y
