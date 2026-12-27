from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch01_bigram"


def _row(specs, y=252, h=72):
    xs = [60, 280, 500, 720]
    parts = []
    boxes = []
    for spec, x in zip(specs, xs):
        parts.append(node(x, y, 180, h, **spec))
        boxes.append((x, 180, x + 90))
    return "\n".join(parts), boxes


def build():
    specs = [
        {"name": "Token stream", "sub": "train split", "kind": "input", "tag": "TOK"},
        {"name": "Count pairs", "sub": "sparse, 268,268 params", "kind": "backend", "tag": "CNT"},
        {"name": "Backoff smoothing", "sub": "alpha = 1.0", "kind": "focal", "tag": "SMOOTH"},
        {"name": "Next-token dist", "sub": "BPB 1.3245", "kind": "store", "tag": "OUT"},
    ]
    nodes_svg, boxes = _row(specs)
    y = 288
    arrows = []
    for i in range(3):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "BIGRAM: COUNT, BACK OFF, PREDICT"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Count table"),
                    ("focal", "The part under test"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 01",
        "Counting bigrams",
        "The chapter 01 bigram flow: the training token stream is counted into a "
        "sparse pair table of 268,268 parameters, smoothed by backoff to the "
        "unigram distribution, and turned into a next-token distribution that "
        "scores 1.3245 BPB.",
        body,
    )
