from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch10-alibi"
W = 128
H = 72
Y = 252
ARROW_Y = Y + H // 2
XS = [40, 228, 416, 604, 792]


def build():
    specs = [
        {"name": "QK scores", "sub": "q k^T / sqrt(d)", "tag": "QK", "kind": "input"},
        {"name": "ALiBi bias", "sub": "m_h * (j - i)", "tag": "BIAS", "kind": "focal"},
        {"name": "Causal mask", "sub": "mask j > i", "tag": "MASK", "kind": "backend"},
        {"name": "Softmax", "sub": "weights per head", "tag": "SOFT", "kind": "backend"},
        {"name": "Output", "sub": "BPB 0.8837", "tag": "OUT", "kind": "store"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    arrows = []
    labels = []
    for i, caption in enumerate(["ADD", "MASK", "SOFTMAX", "ATTEND"]):
        x1 = XS[i] + W
        x2 = XS[i + 1]
        focal = i == 0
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
            zone(28, 196, 904, 168, "ALIBI BIAS ON ATTENTION SCORES"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                44,
                420,
                "PARAMS 14,499,409 / FIXED PER-HEAD SLOPE, NOT LEARNED",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Attention scores"),
                    ("backend", "Score step"),
                    ("focal", "The part under test"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 10",
        "ALiBi: a fixed distance penalty",
        "Attention scores are scaled, a fixed per-head bias proportional to the "
        "distance between query and key is added, and the result is masked and "
        "softmaxed into attention weights and an output.",
        body,
    )
