"""Shared result writer so every chapter lands in the same JSON shape."""

import json
import os
import time


def write_result(chapter: str, seed: int, payload: dict, results_dir: str = "results") -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{chapter}_seed{seed}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def base_result(chapter: str, seed: int, cfg_fields: dict, device: str) -> dict:
    return {
        "chapter": chapter,
        "seed": seed,
        "config": cfg_fields,
        "device": device,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
