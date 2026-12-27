from scripts.diagram_kit import (
    SOFT, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch05-tying-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(64, 144, 160, 72, "Token id", "B x T", tag="IN", kind="input"),
            node(384, 216, 192, 72, "Shared E", "50,257 x 128", tag="TIED", kind="focal"),
            node(696, 144, 180, 72, "Embed rows", "E[token], d=128", tag="LOOKUP", kind="backend"),
            node(64, 336, 160, 72, "Hidden h", "after 8 blocks, d=128", tag="H", kind="input"),
            node(696, 336, 180, 72, "Logits", "h @ E^T, BPB 0.8571", tag="OUT", kind="store"),
            node(384, 416, 192, 64, "Grad add", "lookup + output", tag="SUM", kind="backend"),
        ]
    )
    arrows = [
        arrow([(224, 180), (304, 180), (304, 236), (384, 236)]),
        arrow([(576, 236), (640, 236), (640, 180), (696, 180)]),
        arrow([(224, 372), (280, 372), (280, 268), (384, 268)]),
        arrow([(576, 268), (656, 268), (656, 372), (696, 372)]),
        arrow([(876, 180), (904, 180), (904, 448), (576, 448)]),
        arrow([(760, 408), (760, 492), (480, 492), (480, 480)]),
        arrow([(480, 416), (480, 288)]),
    ]
    labels = [
        label_h(264, 180, "LOOKUP"),
        label_v(640, 208, "ROW t"),
        label_h(252, 372, "PROJ"),
        label_v(656, 320, "SCORE", side="left"),
        label_v(904, 280, "GRAD", side="left"),
        label_v(760, 450, "GRAD", side="right"),
        label_v(480, 352, "ADD"),
    ]
    body = "\n".join(
        [
            text(44, 84, "METHOD: PRESS AND WOLF (2017); INAN ET AL. (2017)",
                 size=8, family="mono", fill=SOFT, anchor="start"),
            zone(40, 100, 880, 400,
                 "ONE SHARED MATRIX: 14,564,945 -> 8,081,792 PARAMS"),
            *arrows,
            *labels,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("focal", "Shared weight"),
                    ("backend", "Model step"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 05",
        "Weight tying: one matrix, two paths",
        "One shared 50,257 by 128 embedding matrix serves both the token "
        "lookup and the output projection, and gradients from the two paths "
        "add into the same weights, cutting 14,564,945 parameters to "
        "8,081,792 and scoring 0.8571 BPB.",
        body,
    )
