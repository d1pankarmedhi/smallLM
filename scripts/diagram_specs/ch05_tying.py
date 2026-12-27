from scripts.diagram_kit import (
    arrow, label_h, label_v, legend, node, svg_page, zone,
)

SLUG = "ch05_tying"


def build():
    specs = [
        (44, 264, 160, 72, "Token ids", "B x T", "IN", "input"),
        (340, 264, 240, 72, "Shared matrix", "50,257 x 128", "TIED", "focal"),
        (700, 176, 180, 72, "Hidden states", "d=128", "STATE", "store"),
        (360, 424, 200, 72, "Logits", "BPB 0.8571 vs 0.8665", "OUT", "store"),
    ]
    nodes_svg = "\n".join(
        node(x, y, w, h, name, sub, tag=tag, kind=kind)
        for x, y, w, h, name, sub, tag, kind in specs
    )
    arrows = [
        arrow([(204, 300), (340, 300)]),
        arrow([(580, 288), (640, 288), (640, 200), (700, 200)]),
        arrow([(700, 224), (664, 224), (664, 312), (580, 312)]),
        arrow([(460, 336), (460, 424)]),
    ]
    labels = [
        label_h(272, 300, "LOOKUP ROWS"),
        label_v(640, 244, "HIDDEN"),
        label_v(664, 268, "OUTPUT PROJ"),
        label_v(460, 380, "LOGITS"),
    ]
    body = "\n".join(
        [
            zone(28, 140, 904, 372, "ONE SHARED MATRIX: 8,081,792 PARAMS"),
            *arrows,
            *labels,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("focal", "Shared weight"),
                    ("store", "State / output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 05",
        "Weight tying",
        "Weight tying in chapter 05: token ids and hidden states both feed one "
        "shared 50,257 by 128 matrix that serves as the embedding lookup rows "
        "and the output projection, scoring 0.8571 BPB against 0.8665 with "
        "8,081,792 parameters.",
        body,
    )
