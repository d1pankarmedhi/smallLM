"""Benchmark inference generation speed across the decoding chapters.

Run: python scripts/bench_generation.py --device cpu

Every chapter uses the same small config, seed, prompt ids, and random weights
(identical parameter names let one checkpoint load into any chapter via
--checkpoint). Greedy decoding (temperature 0) for max_new_tokens 100.
"""

import argparse
import datetime
import importlib
import json
import os
import sys
import time

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from smalllm.core.checkpoint import load_checkpoint  # noqa: E402
from smalllm.core.generate import generate_naive  # noqa: E402

SEED = 1337
MAX_NEW_TOKENS = 100
PROMPT_IDS = [464, 2068, 17, 1710, 257, 307, 1182, 13]
CONFIG = {
    "vocab_size": 50257,
    "context_size": 128,
    "n_embd": 64,
    "n_head": 4,
    "n_layer": 2,
    "dropout": 0.0,
}
CHAPTERS = [
    ("ch04_transformer", "ch04 naive", "naive"),
    ("ch23_kv_cache", "ch23 kv_cache", "model"),
    ("ch24_static_cache", "ch24 static_cache", "model"),
    ("ch25_last_logits", "ch25 last_logits", "model"),
    ("ch27_speculative", "ch27 speculative", "model"),
    ("ch29_batching", "ch29 batching", "model"),
]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device(name)


def load_model(chapter: str, device: torch.device, checkpoint: str | None):
    module = importlib.import_module(f"smalllm.chapters.{chapter}.model")
    cfg = module.Config(**CONFIG)
    torch.manual_seed(SEED)  # same random weights in every chapter with the same names
    model = module.build_model(cfg).to(device)
    if checkpoint:
        load_checkpoint(model, checkpoint, device)
    return model.eval(), cfg


def run_path(model, kind: str, idx: torch.Tensor, context_size: int, device: torch.device):
    with torch.inference_mode():
        if kind == "naive":
            out = generate_naive(model, idx, context_size, MAX_NEW_TOKENS, temperature=0.0)
        else:
            out = model.generate(idx, max_new_tokens=MAX_NEW_TOKENS, temperature=0.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return out


def main():
    parser = argparse.ArgumentParser(description="Benchmark generation speed across inference chapters")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--checkpoint", default=None, help="optional state_dict to load instead of random weights")
    args = parser.parse_args()

    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    prompt = torch.tensor([PROMPT_IDS], dtype=torch.long, device=device)
    weights_note = f"checkpoint {args.checkpoint}" if args.checkpoint else f"random weights (seed {SEED})"

    print(f"device: {device_name} | weights: {weights_note} | max_new_tokens: {MAX_NEW_TOKENS}")
    print(f"config: {CONFIG}")
    print()

    results = {}
    baseline_tokens = None
    for chapter, label, kind in CHAPTERS:
        model, cfg = load_model(chapter, device, args.checkpoint)
        run_path(model, kind, prompt, cfg.context_size, device)  # warmup
        start = time.perf_counter()
        out = run_path(model, kind, prompt, cfg.context_size, device)
        seconds = time.perf_counter() - start
        tokens = out[0, len(PROMPT_IDS):].tolist()
        if baseline_tokens is None:
            baseline_tokens = tokens
        match = tokens == baseline_tokens
        results[chapter] = {
            "label": label,
            "seconds": round(seconds, 6),
            "ms_per_token": round(seconds * 1000.0 / MAX_NEW_TOKENS, 4),
            "tokens_per_sec": round(MAX_NEW_TOKENS / seconds, 2),
            "matches_baseline": match,
            "new_tokens": tokens,
        }

    header = f"| {'chapter':<19} | {'ms/token':>9} | {'tokens/sec':>10} | {'matches baseline':<16} |"
    rule = "+" + "-" * 21 + "+" + "-" * 11 + "+" + "-" * 12 + "+" + "-" * 18 + "+"
    print(rule)
    print(header)
    print(rule)
    for chapter, r in results.items():
        if chapter == "ch04_transformer":
            match_text = "baseline"
        else:
            match_text = "yes" if r["matches_baseline"] else "no"
        print(f"| {chapter:<19} | {r['ms_per_token']:>9.2f} | {r['tokens_per_sec']:>10.2f} | {match_text:<16} |")
    print(rule)

    payload = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": device_name,
        "device_type": device.type,
        "config": CONFIG,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_ids": PROMPT_IDS,
        "weights": {"source": "checkpoint" if args.checkpoint else "random", "seed": SEED, "checkpoint": args.checkpoint},
        "results": results,
    }
    results_path = os.path.join(REPO_ROOT, "results", "inference_bench.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {results_path}")

    mismatched = [c for c, r in results.items() if not r["matches_baseline"]]
    assert not mismatched, f"greedy tokens differ from ch04 naive: {mismatched}"


if __name__ == "__main__":
    main()
