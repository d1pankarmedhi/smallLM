from scripts.diagram_kit import (
    MUTED, SOFT, arrow, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch17-optimizer-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(40, 152, 120, 72, "Gradient g", sub="per coordinate", tag="IN", kind="input"),
            node(184, 152, 152, 72, "Running moments", sub="m: 0.9, v: 0.95", tag="EMA", kind="store"),
            node(360, 152, 160, 72, "Bias correction", sub="m/(1-b1^t), v/(1-b2^t)", tag="HAT", kind="backend"),
            node(544, 152, 152, 72, "Adaptive step", sub="lr 1e-3, eps 1e-9", tag="STEP", kind="backend"),
            node(360, 320, 160, 72, "Weights theta", sub="14.5M params", tag="IN", kind="input"),
            node(544, 320, 152, 72, "Decay by rank", sub="2D: 0.1 / 1D: 0.0", tag="WD", kind="focal"),
            node(768, 236, 144, 72, "Updated theta", sub="step + decay", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        arrow([(160, 188), (184, 188)]),
        arrow([(336, 188), (360, 188)]),
        arrow([(520, 188), (544, 188)]),
        arrow([(520, 356), (544, 356)]),
        arrow([(696, 188), (736, 188), (736, 244), (768, 244)]),
        arrow([(696, 356), (736, 356), (736, 276), (768, 276)]),
    ]
    labels = [
        label_v(736, 332, "DECAY", side="right"),
    ]
    body = "\n".join(
        [
            text(
                40,
                88,
                "ADAPTED FROM ALGORITHM 2 OF LOSHCHILOV AND HUTTER (2019)",
                size=8,
                family="mono",
                fill=SOFT,
                anchor="start",
                ls="0.08em",
            ),
            zone(40, 104, 880, 356, "WEIGHT UPDATE WITH DECOUPLED DECAY"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                64,
                420,
                "theta = theta - lr * m_hat / (sqrt(v_hat) + eps) - lr * wd * theta",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            text(
                64,
                444,
                "VAL BPB 0.8621 / 14,564,945 PARAMS / 2D 14,504,192 / 1D 60,753",
                size=9,
                family="mono",
                fill=SOFT,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Gradient or weights"),
                    ("store", "Moments and result"),
                    ("backend", "AdamW step"),
                    ("focal", "Decay by rank"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Method - Chapter 17",
        "AdamW: adaptive step plus decoupled decay",
        "Per-coordinate moments m and v are bias corrected and turned into an adaptive "
        "step, while a separate decoupled decay term is applied at 0.1 to 2-D matrices "
        "and 0.0 to 1-D parameters, ending at val BPB 0.8621.",
        body,
    )
