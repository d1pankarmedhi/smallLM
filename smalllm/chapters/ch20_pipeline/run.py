"""Chapter 20: the input pipeline.

Before the model sees a token, something has to turn a flat list of token ids
into (x, y) batches. There are two ways to do it:

    old approach: walk the corpus once, slice every sliding window, and keep
    each window as its own tensor in two Python lists. Python object overhead
    and one tensor allocation per window make startup slow and memory large,
    even though every window is just a view into the same token array.

    harness approach: keep the token tensor and slice windows on the fly in
    Batcher.next. Each batch indexes one shared tensor, so startup is a few
    lines and memory is the corpus itself.

    python -m smalllm.chapters.ch20_pipeline.run --corpus data/tinystories_valid.txt

The script measures, on the first --slice-tokens tokens of the training split:

    (a) startup time and memory of the old materialized-window approach
        (stride 1, context 256);
    (b) the same slice fed on the fly by Batcher, one batch at a time;
    (c) DataLoader throughput in batches/s for num_workers 0, 2, 4 on a
        TensorDataset of those windows, batch_size 32, capped to
        --max-loader-items so the whole script finishes quickly on CPU.

DataLoader workers earn their keep when each __getitem__ does real
per-sample work (tokenization, augmentation, decoding). On a TensorDataset
the per-sample work is a tuple lookup, so the extra processes and the IPC
cost dominate, and on Windows each worker pays the spawn cost of a fresh
interpreter that re-imports torch. Workers help with real work, not with
zero work. Nothing here is trained.
"""

import argparse
import math
import sys
import time

import torch
from torch.utils.data import DataLoader, TensorDataset

from smalllm.core.config import TrainConfig
from smalllm.core.data import Batcher, Corpus
from smalllm.core.results import base_result, write_result
from smalllm.core.tokenizer import Tokenizer

try:
    import psutil
except ImportError:
    psutil = None


def rss_mb() -> float | None:
    if psutil is None:
        return None
    return psutil.Process().memory_info().rss / 1e6


def materialize_windows(ids: list[int], context: int, stride: int):
    """Old approach: one fresh tensor per window, held in Python lists."""
    inputs = []
    targets = []
    for i in range(0, len(ids) - context, stride):
        inputs.append(torch.tensor(ids[i : i + context], dtype=torch.long))
        targets.append(torch.tensor(ids[i + 1 : i + context + 1], dtype=torch.long))
    return inputs, targets


def accounted_mb(tensors) -> float:
    """Fallback retained size when psutil is unavailable: tensor storage plus Python overhead."""
    total = sys.getsizeof(tensors)
    for t in tensors:
        total += sys.getsizeof(t) + t.numel() * t.element_size()
    return total / 1e6


def loader_throughput(inputs, targets, items: int, batch_size: int, workers: int, seed: int) -> dict:
    dataset = TensorDataset(torch.stack(inputs[:items]), torch.stack(targets[:items]))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
    )
    t0 = time.perf_counter()
    batches = 0
    for _xb, _yb in loader:
        batches += 1
    elapsed = time.perf_counter() - t0
    return {
        "num_workers": workers,
        "batches": batches,
        "seconds": round(elapsed, 3),
        "batches_per_s": round(batches / elapsed, 1) if elapsed > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Chapter 20: input pipeline")
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--val-frac", type=float, default=TrainConfig.val_frac)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--slice-tokens", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-loader-items", type=int, default=2048)
    parser.add_argument("--workers", default="0,2,4")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    workers_list = [int(w) for w in args.workers.split(",") if w.strip()]

    tokenizer = Tokenizer()
    corpus = Corpus(args.corpus, tokenizer, args.val_frac)
    slice_tokens = corpus.train[: args.slice_tokens]
    ids = slice_tokens.tolist()

    # (a) old approach: materialize every window on the slice.
    mem_before = rss_mb()
    t0 = time.perf_counter()
    inputs, targets = materialize_windows(ids, args.context, args.stride)
    old_setup_s = time.perf_counter() - t0
    mem_after = rss_mb()
    n_windows = len(inputs)
    if mem_before is not None and mem_after is not None:
        old_memory_mb = max(0.0, mem_after - mem_before)
        memory_method = "process rss delta"
    else:
        old_memory_mb = accounted_mb(inputs) + accounted_mb(targets)
        memory_method = "tensor storage plus Python object sizes"

    # (b) harness Batcher: slice the same token tensor on the fly.
    mem_before = rss_mb()
    t0 = time.perf_counter()
    batcher = Batcher(slice_tokens, args.context, args.batch_size, seed=args.seed)
    batcher_setup_s = time.perf_counter() - t0
    mem_after = rss_mb()
    if mem_before is not None and mem_after is not None:
        batcher_memory_mb = max(0.0, mem_after - mem_before)
    else:
        batcher_memory_mb = (sys.getsizeof(batcher) + (args.context * 8)) / 1e6

    n_batches = math.ceil(n_windows / args.batch_size)
    device = torch.device("cpu")
    t0 = time.perf_counter()
    for _ in range(n_batches):
        batcher.next(device)
    batcher_feed_s = time.perf_counter() - t0
    batcher_batches_per_s = round(n_batches / batcher_feed_s, 1)

    # (c) DataLoader throughput on a capped TensorDataset of those windows.
    loader_items = min(n_windows, args.max_loader_items)
    loader_rows = [
        loader_throughput(inputs, targets, loader_items, args.batch_size, w, args.seed)
        for w in workers_list
    ]

    print(f"corpus            {args.corpus}")
    print(f"slice tokens      {len(ids):,}")
    print(f"context           {args.context}")
    print(f"stride            {args.stride}")
    print(f"windows           {n_windows:,}")
    print(f"memory method     {memory_method}")
    print()
    print("input pipeline")
    print(f"{'approach':<28} {'setup s':>9} {'memory MB':>11} {'batches/s':>11}")
    print(f"{'python list windows (old)':<28} {old_setup_s:>9.3f} {old_memory_mb:>11.1f} {'n/a':>11}")
    print(
        f"{'Batcher on the fly':<28} {batcher_setup_s:>9.3f} {batcher_memory_mb:>11.1f} "
        f"{batcher_batches_per_s:>11.1f}"
    )
    print()
    print(f"Batcher streamed {n_batches:,} batches of {args.batch_size} in {batcher_feed_s:.3f}s")
    print()
    print(f"DataLoader throughput ({loader_items:,} windows, batch_size {args.batch_size})")
    print(f"{'num_workers':>11} {'batches':>9} {'seconds':>9} {'batches/s':>11}")
    for row in loader_rows:
        print(
            f"{row['num_workers']:>11} {row['batches']:>9,} {row['seconds']:>9.3f} "
            f"{row['batches_per_s']:>11.1f}"
        )
    print()

    payload = base_result(
        "ch20_pipeline",
        args.seed,
        {
            "corpus_path": args.corpus,
            "val_frac": args.val_frac,
            "context": args.context,
            "stride": args.stride,
            "slice_tokens": args.slice_tokens,
            "batch_size": args.batch_size,
            "max_loader_items": args.max_loader_items,
            "workers": workers_list,
            "memory_method": memory_method,
        },
        "cpu",
    )
    payload.update(
        {
            "params": 0,
            "steps": 0,
            "tokens_seen": 0,
            "n_train_tokens": corpus.n_train,
            "n_val_tokens": corpus.n_val,
            "vocab_size": tokenizer.vocab_size,
            "slice_tokens_used": len(ids),
            "windows": n_windows,
            "old_approach": {
                "setup_s": round(old_setup_s, 3),
                "memory_mb": round(old_memory_mb, 1),
                "windows": n_windows,
            },
            "batcher": {
                "setup_s": round(batcher_setup_s, 3),
                "memory_mb": round(batcher_memory_mb, 1),
                "batches": n_batches,
                "feed_seconds": round(batcher_feed_s, 3),
                "batches_per_s": batcher_batches_per_s,
                "tokens_per_s": round(n_batches * args.batch_size * args.context / batcher_feed_s, 1),
            },
            "dataloader": {
                "items": loader_items,
                "batch_size": args.batch_size,
                "rows": loader_rows,
            },
            "final": {
                "old_setup_s": round(old_setup_s, 3),
                "batcher_setup_s": round(batcher_setup_s, 3),
                "batcher_batches_per_s": batcher_batches_per_s,
                "loader_batches_per_s_workers0": loader_rows[0]["batches_per_s"],
                "loader_batches_per_s_best": max(r["batches_per_s"] for r in loader_rows),
            },
            "samples": [],
        }
    )
    path = write_result("ch20_pipeline", args.seed, payload, args.results_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
