from scripts.diagram_kit import MUTED, arrow, legend, linear_row, svg_page, text, zone

SLUG = "ch00_metric"


def build():
    specs = [
        {"name": "Corpus text", "sub": "22.5 MB", "kind": "input", "tag": "TXT"},
        {"name": "Tokenizer", "sub": "50,257 BPE", "kind": "backend", "tag": "TOK"},
        {"name": "Train / val split", "sub": "5.26M / 0.28M tokens", "kind": "backend", "tag": "SPLIT"},
        {"name": "Cross entropy", "sub": "nats per token", "kind": "backend", "tag": "LOSS"},
        {"name": "BPB formula", "sub": "nats/ln2 / 4.07 B/tok", "kind": "focal", "tag": "BPB"},
    ]
    nodes_svg, boxes = linear_row(specs, y=252, h=72)
    y = 288
    arrows = []
    for i in range(4):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "METRIC CHAIN: FROM CORPUS TO BPB"),
            *arrows,
            nodes_svg,
            text(
                44,
                392,
                "BPB BASELINES: UNIFORM 3.837 / UNIGRAM 2.08",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Metric step"),
                    ("focal", "The metric under test"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 00",
        "From corpus to bits per byte",
        "The chapter 00 metric chain: corpus text becomes 50,257 BPE tokens, "
        "splits into 5.26M train and 0.28M validation tokens, is scored by cross "
        "entropy in nats, and converts to bits per byte, with uniform 3.837 and "
        "unigram 2.08 baselines.",
        body,
    )
