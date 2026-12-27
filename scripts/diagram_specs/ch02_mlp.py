from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch02_mlp"


def build():
    specs = [
        {"name": "Token window", "sub": "64-token context", "kind": "input", "tag": "IN"},
        {"name": "Embedding", "sub": "50,257 x 64", "kind": "backend", "tag": "EMB"},
        {"name": "Concat", "sub": "64 x 64 -> 4,096", "kind": "backend", "tag": "FLAT"},
        {"name": "Hidden 208", "sub": "4,096 -> 208, ReLU", "kind": "focal", "tag": "MLP"},
        {"name": "Output head", "sub": "208 -> 50,257", "kind": "backend", "tag": "HEAD"},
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
            zone(28, 196, 904, 168, "FIXED-WINDOW MLP: 14,572,337 PARAMS"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Model layer"),
                    ("focal", "The part under test"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 02",
        "The fixed-window MLP",
        "The chapter 02 fixed-window MLP: a 64-token context is embedded, "
        "concatenated into a flat 4,096-wide vector, passed through a 208-wide "
        "ReLU hidden layer, and projected by the output head to 50,257 scores, "
        "with 14,572,337 parameters.",
        body,
    )
