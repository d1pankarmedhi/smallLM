"""Render one chapter diagram spec to docs/diagrams/<chapter>.html.

Usage: python scripts/build_diagram.py ch04_transformer
"""

import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/build_diagram.py <chapter_id>")
    chapter = sys.argv[1]
    mod = importlib.import_module(f"scripts.diagram_specs.{chapter}")
    html = mod.build()
    out_dir = os.path.join(ROOT, "docs", "diagrams")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{chapter}.html")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
