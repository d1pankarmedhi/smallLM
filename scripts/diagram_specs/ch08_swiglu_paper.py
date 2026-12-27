from scripts.diagram_kit import (
    INK, MUTED, SOFT, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch08-swiglu-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(64, 224, 144, 72, "Input x", "B, T, 128", tag="IN", kind="input"),
            node(280, 120, 192, 72, "Gate proj", "W_gate: 128 -> 344", tag="GATE", kind="backend"),
            node(536, 120, 144, 72, "SiLU", "z * sigmoid(z)", tag="ACT", kind="backend"),
            node(280, 328, 192, 72, "Up proj", "W_up: 128 -> 344", tag="UP", kind="backend"),
            node(520, 264, 160, 72, "Multiply", "silu(gate) * up", tag="MUL", kind="focal"),
            node(736, 264, 160, 72, "Down proj", "W_down: 344 -> 128", tag="DOWN", kind="backend"),
            node(736, 360, 160, 64, "MLP output", "BPB 0.8379", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        arrow([(208, 248), (236, 248), (236, 156), (280, 156)]),
        arrow([(208, 272), (264, 272), (264, 364), (280, 364)]),
        arrow([(472, 156), (536, 156)]),
        arrow([(608, 192), (608, 264)]),
        arrow([(472, 364), (608, 364), (608, 336)]),
        arrow([(680, 300), (736, 300)]),
        arrow([(816, 336), (816, 360)]),
    ]
    labels = [
        label_v(236, 214, "GATE", side="right"),
        label_v(264, 304, "UP", side="right"),
        label_v(608, 228, "GATED", side="right"),
        label_h(540, 364, "UP"),
        label_h(708, 300, "DOWN"),
    ]
    body = "\n".join(
        [
            text(44, 84, "METHOD: SHAZEER (2020); DAUPHIN ET AL. (2017)",
                 size=8, family="mono", fill=SOFT, anchor="start"),
            zone(40, 100, 880, 344, "SWIGLU: SILU(GATE(X)) * UP(X), THEN DOWN"),
            *arrows,
            *labels,
            nodes_svg,
            text(480, 466,
                 "RELU MLP: 2 * 128 * 512 = 131,072 WEIGHTS (HIDDEN 512)",
                 size=9, family="mono", fill=MUTED),
            text(480, 490,
                 "SWIGLU: 3 * 128 * 344 = 132,096 WEIGHTS, ALL BIAS FREE, +3,072 TOTAL",
                 size=9, family="mono", fill=MUTED),
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Projection"),
                    ("focal", "Gate product"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 08",
        "SwiGLU: gated feed-forward block",
        "A bias-free SwiGLU block projects a 128-wide vector through gate "
        "and up branches to 344, multiplies silu(gate) with up, and projects "
        "back to 128 through down, matching the 4x ReLU MLP weight count.",
        body,
    )
