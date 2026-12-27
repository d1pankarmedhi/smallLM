from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch26-sampling"
XS = [40, 192, 344, 496, 648, 800]
W = 120
Y = 252
H = 72


def build():
    specs = [
        {"name": "Logits", "sub": "(B, V)", "kind": "input", "tag": "LOGITS"},
        {"name": "Rep. penalty", "sub": "push down used", "kind": "backend", "tag": "REPEAT"},
        {"name": "Temperature", "sub": "0 = greedy argmax", "kind": "backend", "tag": "TEMP"},
        {"name": "Top-k / top-p", "sub": "truncate the tail", "kind": "backend", "tag": "FILTER"},
        {"name": "Sample", "sub": "multinomial draw", "kind": "focal", "tag": "DRAW"},
        {"name": "Stop at EOS", "sub": "all rows ended", "kind": "store", "tag": "EOS"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    y = Y + H // 2
    arrows = [
        arrow([(XS[i] + W, y), (XS[i + 1], y)]) for i in range(len(XS) - 1)
    ]
    body = "\n".join(
        [
            zone(24, 196, 912, 168, "DECODING: KNOBS ON FIXED LOGITS"),
            *arrows,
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
        "Architecture / Chapter 26",
        "Decoding strategies",
        "Model logits pass through repetition penalty, temperature, and top-k or "
        "top-p truncation before multinomial sampling, with temperature 0 meaning "
        "greedy argmax and generation stopping at EOS.",
        body,
    )
