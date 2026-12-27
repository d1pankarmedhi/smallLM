"""Render the master results table from results/<chapter>.json.

    python scripts/results_table.py

Writes docs/RESULTS.md and replaces the block between the markers
RESULTS:START and RESULTS:END in README.md if both markers exist.

Numbers come only from measured JSON files. A chapter with no results file
renders as "not measured yet".
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_manifest import CHAPTERS  # noqa: E402


def fmt(value, digits=4):
    if value is None:
        return "not measured yet"
    return f"{value:.{digits}f}"


def load(results_dir: str, chapter: str) -> dict | None:
    path = os.path.join(results_dir, f"{chapter}.json")
    if not os.path.exists(path):
        path = os.path.join(results_dir, f"{chapter}_seed1337.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "val_bpb_mean" in data:
        return data
    # single-run file: present it as a one-seed result
    final = data.get("final", {})
    return {
        "chapter": chapter,
        "seeds": [data.get("seed")],
        "params": data.get("params"),
        "uniform_bpb": data.get("uniform_bpb"),
        "val_bpb_mean": final.get("val_bpb"),
        "val_bpb_std": None,
        "wall_time_s_mean": data.get("wall_time_s"),
        "train_tokens_per_s_mean": data.get("train_tokens_per_s"),
        "peak_memory_mb": data.get("peak_memory_mb"),
        "device": data.get("device"),
    }


def render(results_dir: str) -> str:
    lines = [
        "| Ch | What changes | Params | Val BPB | Seeds | Train tok/s | Wall time | Device |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for entry in CHAPTERS:
        row = load(results_dir, entry["id"])
        if row is None:
            lines.append(
                f"| {entry['num']} | {entry['change']} | | not measured yet | | | | |"
            )
            continue
        params = f"{row['params']:,}" if row.get("params") else "-"
        if row.get("val_bpb_mean") is None:
            bpb = "see chapter page"
        else:
            bpb = fmt(row.get("val_bpb_mean"))
            if row.get("val_bpb_std"):
                bpb += f" +- {row['val_bpb_std']:.4f}"
        seeds = len(row.get("seeds") or [])
        tps = row.get("train_tokens_per_s_mean")
        tps = f"{tps:,.0f}" if tps else "-"
        wall = row.get("wall_time_s_mean")
        wall = f"{wall:.0f}s" if wall else "-"
        device = row.get("device") or "-"
        lines.append(
            f"| {entry['num']} | {entry['change']} | {params} | {bpb} | {seeds} | {tps} | {wall} | {device} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--out", default="docs/RESULTS.md")
    args = parser.parse_args()

    table = render(args.results_dir)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# Measured results\n\n" + table)
    print(f"wrote {args.out}")

    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if os.path.exists(args.readme):
        text = open(args.readme, encoding="utf-8").read()
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            text = head + start + "\n" + table + "\n" + end + tail
            with open(args.readme, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"updated table in {args.readme}")


if __name__ == "__main__":
    main()
