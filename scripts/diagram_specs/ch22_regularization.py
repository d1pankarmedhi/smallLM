from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch22-regularization"


def build():
    nodes_svg = "\n".join(
        [
            node(40, 252, 180, 72, "Trained model", sub="14.6M params, 5.2M tokens", tag="RUN", kind="input"),
            node(264, 252, 160, 72, "Does it overfit?", sub="empirical question", tag="TEST", kind="focal"),
            node(500, 152, 220, 72, "Dropout sweep", sub="0.0 / 0.1 / 0.3", tag="DROP", kind="backend"),
            node(500, 352, 220, 72, "Weight decay", sub="0.0 / 0.1 / 0.3", tag="WD", kind="backend"),
            node(780, 252, 140, 72, "Held-out BPB", sub="not measured yet", tag="HOLD", kind="optional"),
        ]
    )
    arrows = [
        arrow([(220, 288), (264, 288)]),
        arrow([(424, 276), (464, 276), (464, 188), (500, 188)]),
        arrow([(424, 300), (464, 300), (464, 388), (500, 388)]),
        arrow([(720, 188), (752, 188), (752, 276), (780, 276)], dashed=True, width=1),
        arrow([(720, 388), (752, 388), (752, 300), (780, 300)], dashed=True, width=1),
    ]
    body = "\n".join(
        [
            zone(28, 116, 904, 336, "DOES THE MODEL OVERFIT? TWO SWEEPS"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Trained model"),
                    ("focal", "Overfit question"),
                    ("backend", "Regularizer sweep"),
                    ("optional", "Held-out BPB"),
                    ("line-dashed", "Pending result"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 22",
        "Does the model overfit?",
        "A model with 14.6M parameters trained on 5.2M tokens is asked whether it overfits, "
        "then swept over dropout 0.0, 0.1, 0.3 and weight decay 0.0, 0.1, 0.3 toward a "
        "held-out BPB that is not measured yet.",
        body,
    )
