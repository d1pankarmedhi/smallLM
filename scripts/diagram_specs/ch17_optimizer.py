from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch17-optimizer"


def build():
    nodes_svg = "\n".join(
        [
            node(40, 252, 180, 72, "Parameter tensor", sub="14.6M params", tag="PARAMS", kind="input"),
            node(276, 252, 160, 72, "Tensor rank", sub="2D or 1D", tag="RANK", kind="backend"),
            node(520, 152, 240, 72, "2D matrices", sub="51 tensors, decay 0.1", tag="2D", kind="backend"),
            node(520, 352, 240, 72, "1D biases + norms", sub="59 tensors, decay 0.0", tag="1D", kind="focal"),
            node(800, 252, 120, 72, "Val BPB", sub="0.8621, seed 1", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        arrow([(220, 288), (276, 288)]),
        arrow([(436, 276), (480, 276), (480, 188), (520, 188)]),
        arrow([(436, 300), (480, 300), (480, 388), (520, 388)]),
        arrow([(760, 188), (780, 188), (780, 276), (800, 276)]),
        arrow([(760, 388), (780, 388), (780, 300), (800, 300)]),
    ]
    body = "\n".join(
        [
            zone(28, 116, 904, 336, "WEIGHT DECAY BY PARAMETER SHAPE"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Parameter tensor"),
                    ("backend", "Rank and 2D group"),
                    ("focal", "1D zero-decay group"),
                    ("store", "Validation result"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 17",
        "Weight decay by parameter shape",
        "AdamW splits the 14.6M-parameter model by tensor rank: 51 two-dimensional "
        "matrices get weight decay 0.1, 59 one-dimensional biases and norm gains get "
        "0.0, and the run reaches a val BPB of 0.8621.",
        body,
    )
