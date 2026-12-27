from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch12-shape"
W = 320
H = 72
X_LEFT = 64
X_RIGHT = 576
ROW1_Y = 196
ROW2_Y = 340
ARROW_X1 = X_LEFT + W
ARROW_CX = (ARROW_X1 + X_RIGHT) // 2


def build():
    row1 = "\n".join(
        [
            node(X_LEFT, ROW1_Y, W, H, "Baseline", "8 layers x width 128", "CH04", "backend"),
            node(X_RIGHT, ROW1_Y, W, H, "BPB 0.8665", "556 s wall time", "VAL", "store"),
        ]
    )
    row2 = "\n".join(
        [
            node(X_LEFT, ROW2_Y, W, H, "Deep-thin", "43 layers x width 96", "CH12", "focal"),
            node(X_RIGHT, ROW2_Y, W, H, "BPB 0.8112", "2036 s wall time", "VAL", "store"),
        ]
    )
    arrows = [
        arrow([(ARROW_X1, ROW1_Y + H // 2), (X_RIGHT, ROW1_Y + H // 2)]),
        arrow(
            [(ARROW_X1, ROW2_Y + H // 2), (X_RIGHT, ROW2_Y + H // 2)],
            color=ACCENT,
            marker="arrow-accent",
        ),
    ]
    labels = [label_h(ARROW_CX, ROW2_Y + H // 2, "LOWER BPB", color=ACCENT)]
    body = "\n".join(
        [
            zone(28, 152, 904, 312, "SAME PARAMETER BUDGET: 14,545,681"),
            *arrows,
            *labels,
            row1,
            row2,
            text(
                44,
                496,
                "PARAMS 14,545,681 BOTH / BPB 0.8112 VS 0.8665 / 2036 s VS 556 s",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("backend", "Baseline shape"),
                    ("focal", "Deep-thin shape"),
                    ("store", "Measured result"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 12",
        "Width versus depth at fixed params",
        "Two model shapes at the same 14,545,681 parameters: the eight-layer "
        "width-128 baseline and the focal 43-layer width-96 deep-thin model, with "
        "their validation bits per byte and wall times.",
        body,
    )
