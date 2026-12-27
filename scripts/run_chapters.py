"""Run chapters over several seeds, then aggregate the results.

    python scripts/run_chapters.py --chapters ch04_transformer,ch05_tying --seeds 1,2,3

Each run is a subprocess of the shared harness, so a crash in one seed does
not take the rest down. Aggregated rows are written to results/<chapter>.json.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys


def aggregate(chapter: str, seeds: list[int], results_dir: str) -> dict | None:
    runs = []
    for seed in seeds:
        path = os.path.join(results_dir, f"{chapter}_seed{seed}.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    if not runs:
        print(f"{chapter}: no runs found, skipping aggregate")
        return None
    bpbs = [r["final"]["val_bpb"] for r in runs if r.get("final", {}).get("val_bpb") is not None]
    summary = {
        "chapter": chapter,
        "seeds": [r["seed"] for r in runs],
        "params": runs[0]["params"],
        "uniform_bpb": runs[0].get("uniform_bpb"),
        "val_bpb_runs": [round(x, 4) for x in bpbs],
        "val_bpb_mean": round(statistics.mean(bpbs), 4) if bpbs else None,
        "val_bpb_std": (round(statistics.pstdev(bpbs), 4) if len(bpbs) > 1 else 0.0) if bpbs else None,
        "final": runs[0].get("final"),
        "wall_time_s_mean": round(statistics.mean(r.get("wall_time_s", 0) for r in runs), 1),
        "train_tokens_per_s_mean": round(
            statistics.mean(r.get("train_tokens_per_s", 0) for r in runs), 1
        ),
        "peak_memory_mb": max((r.get("peak_memory_mb") or 0) for r in runs),
        "device": runs[0].get("device"),
        "tokens_seen": runs[0].get("tokens_seen"),
    }
    out = os.path.join(results_dir, f"{chapter}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{chapter}: mean val BPB {summary['val_bpb_mean']} +- {summary['val_bpb_std']} over {len(runs)} seeds")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run chapters over seeds and aggregate")
    parser.add_argument("--chapters", required=True, help="comma separated chapter folders")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    chapters = [c.strip() for c in args.chapters.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    for chapter in chapters:
        for seed in seeds:
            cmd = [sys.executable, "-m", "smalllm.core.train", "--chapter", chapter,
                   "--seed", str(seed), "--results-dir", args.results_dir]
            if args.corpus:
                cmd += ["--corpus", args.corpus]
            if args.device:
                cmd += ["--device", args.device]
            for item in args.set:
                cmd += ["--set", item]
            print(f"$ {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
        aggregate(chapter, seeds, args.results_dir)


if __name__ == "__main__":
    main()
