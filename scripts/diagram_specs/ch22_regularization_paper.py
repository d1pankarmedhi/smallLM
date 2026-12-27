from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch22-regularization-paper"


def build():
    nodes_svg = "\n".join(
        [
            # Dropout: training path has the mask and inverted scale; evaluation is identity.
            node(64, 120, 160, 72, "Train input", sub="(16, 512, 512)", tag="IN", kind="input"),
            node(272, 120, 200, 72, "Mask, scale", sub="keep 0.9, x 1/0.9", tag="p=0.1", kind="focal"),
            node(520, 120, 180, 72, "Train output", sub="zeros + x1.111", tag="OUT", kind="backend"),
            node(64, 216, 160, 64, "Eval input", sub="(16, 512, 512)", tag="IN", kind="input"),
            node(272, 216, 200, 64, "Identity", sub="no mask, p = 0", tag="EVAL", kind="store"),
            node(520, 216, 180, 64, "Eval output", sub="same as baseline", tag="OUT", kind="store"),
            # Weight decay: one AdamW group over every parameter in this chapter.
            node(64, 352, 180, 72, "Parameters w", sub="one AdamW group", tag="W", kind="input"),
            node(292, 352, 200, 72, "Decay step", sub="w = w x (1 - lr x wd)", tag="ADAMW", kind="focal"),
        ]
    )
    arrows = [
        arrow([(224, 156), (272, 156)]),
        arrow([(472, 156), (520, 156)]),
        arrow([(224, 248), (272, 248)]),
        arrow([(472, 248), (520, 248)]),
        arrow([(244, 388), (292, 388)]),
    ]
    body = "\n".join(
        [
            zone(28, 88, 904, 216, "DROPOUT (p = 0.1 DEFAULT)"),
            zone(28, 328, 904, 136, "WEIGHT DECAY (ONE ADAMW GROUP)"),
            *arrows,
            nodes_svg,
            text(520, 380, "Two three-point sweeps: dropout and wd at 0.0 / 0.1 / 0.3.", size=9, anchor="start", fill="#4f5d75"),
            text(520, 404, "No measured row yet for this chapter.", size=9, anchor="start", fill="#4f5d75"),
            text(
                40,
                506,
                "Method: Srivastava et al. (2014); Loshchilov and Hutter (2019). Inverted dropout as in PyTorch.",
                size=8,
                family="mono",
                anchor="start",
                fill="#4f5d75",
            ),
            legend(
                [
                    ("input", "Activations or weights"),
                    ("focal", "Regularizer step"),
                    ("backend", "Training output"),
                    ("store", "Evaluation path"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism / Chapter 22",
        "Dropout and decoupled weight decay",
        "Dropout at training masks activations with keep probability 0.9 and scales survivors by "
        "1.111, while evaluation is the identity; in this chapter AdamW applies one decoupled decay "
        "factor to all parameters, and the dropout and weight decay sweeps have no measured row yet.",
        body,
    )
