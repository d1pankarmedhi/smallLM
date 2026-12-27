from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch09-rope"
W = 128
H = 72
Y = 252
ARROW_Y = Y + H // 2
XS = [40, 228, 416, 604, 792]


def build():
    specs = [
        {"name": "q and k", "sub": "inside each head", "tag": "IN", "kind": "input"},
        {"name": "2D pairs", "sub": "adjacent channels", "tag": "PAIR", "kind": "backend"},
        {"name": "Rotate", "sub": "by m * theta_i", "tag": "ROPE", "kind": "focal"},
        {"name": "Dot product", "sub": "depends on m - n", "tag": "QK", "kind": "backend"},
        {"name": "Attention", "sub": "BPB 0.7999", "tag": "OUT", "kind": "store"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    arrows = []
    labels = []
    for i, caption in enumerate(["SPLIT", "ROTATE", "DOT", "ATTEND"]):
        x1 = XS[i] + W
        x2 = XS[i + 1]
        focal = i == 1
        arrows.append(
            arrow(
                [(x1, ARROW_Y), (x2, ARROW_Y)],
                color=ACCENT if focal else MUTED,
                marker="arrow-accent" if focal else "arrow",
            )
        )
        labels.append(
            label_h((x1 + x2) // 2, ARROW_Y, caption, color=ACCENT if focal else MUTED)
        )
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "ROPE INSIDE EACH HEAD"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                44,
                420,
                "PARAMS 14,499,409 / POSITION TABLE REMOVED, -65,536 PARAMS",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Query and key vectors"),
                    ("backend", "RoPE step"),
                    ("focal", "The part under test"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 09",
        "RoPE: position by rotation",
        "Queries and keys are split into adjacent channel pairs, each pair is "
        "rotated by an angle that grows with the token index, and the resulting "
        "dot product depends only on the distance between the two tokens before "
        "it feeds attention.",
        body,
    )
