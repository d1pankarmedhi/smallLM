from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch03_attention"


def build():
    specs = [
        {"name": "Tokens", "sub": "B x T, d=128", "kind": "input", "tag": "IN"},
        {"name": "QKV projections", "sub": "one head, d=128", "kind": "backend", "tag": "PROJ"},
        {"name": "Scaled scores", "sub": "q k^T / sqrt(d)", "kind": "backend", "tag": "QK"},
        {"name": "Causal softmax", "sub": "mask, softmax", "kind": "focal", "tag": "MASK"},
        {"name": "Weighted V sum", "sub": "attention output", "kind": "backend", "tag": "OUT"},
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
            zone(28, 196, 904, 168, "SINGLE-HEAD ATTENTION: 12,998,097 PARAMS"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Attention step"),
                    ("focal", "The part under test"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 03",
        "Single-head causal attention",
        "The chapter 03 single-head causal attention path: tokens form query, "
        "key and value projections, are scored by q k transpose over sqrt(d), "
        "masked and softmaxed over earlier positions, and mixed as a weighted "
        "sum of values, with 12,998,097 parameters.",
        body,
    )
