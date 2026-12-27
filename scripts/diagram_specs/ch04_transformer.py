from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch04-transformer"


def build():
    specs = [
        {"name": "Token ids", "sub": "B x T", "kind": "input", "tag": "IN"},
        {"name": "Embedding", "sub": "tok + pos, d=128", "kind": "backend", "tag": "EMB"},
        {"name": "Transformer", "sub": "8 blocks, causal", "kind": "focal", "tag": "CORE"},
        {"name": "Output head", "sub": "128 -> 50,257", "kind": "backend", "tag": "HEAD"},
        {"name": "Logits + loss", "sub": "cross entropy, BPB", "kind": "store", "tag": "OUT"},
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
            zone(28, 196, 904, 168, "THE TRANSFORMER BASELINE"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Model layer"),
                    ("focal", "The part under test"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 04",
        "The chapter 04 transformer",
        "Data path of the baseline transformer: token ids become embeddings, pass "
        "through eight causal blocks, and are projected by the output head to logits "
        "and a cross-entropy loss measured in bits per byte.",
        body,
    )
