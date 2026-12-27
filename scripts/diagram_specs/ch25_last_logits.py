from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, zone

SLUG = "ch25-last-logits"
XS = [48, 276, 504, 732]
W = 180
Y = 252
H = 72


def build():
    specs = [
        {"name": "Hidden states", "sub": "(B, T, 128)", "kind": "input", "tag": "BODY"},
        {"name": "Last position", "sub": "hidden[:, -1:, :]", "kind": "focal", "tag": "SLICE"},
        {"name": "lm_head", "sub": "128 -> 50,257", "kind": "backend", "tag": "HEAD"},
        {"name": "Logits", "sub": "(B, V)", "kind": "store", "tag": "OUT"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    y = Y + H // 2
    arrows = []
    for i in range(3):
        x1 = XS[i] + W
        x2 = XS[i + 1]
        arrows.append(arrow([(x1, y), (x2, y)]))
    label = label_h((XS[1] + W + XS[2]) // 2, y, "1 ROW")
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "HEAD 6.43M MACS VS 1.57M BODY"),
            *arrows,
            label,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Pipeline step"),
                    ("focal", "Focal step"),
                    ("store", "Output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 25",
        "Output head on the last position",
        "Hidden states for every position are sliced down to the last position "
        "before the output head projects it to logits, because the head costs "
        "about 6.43M MACs per position against 1.57M for the transformer body.",
        body,
    )
