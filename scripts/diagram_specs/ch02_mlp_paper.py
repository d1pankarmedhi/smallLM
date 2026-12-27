from scripts.diagram_kit import (
    MUTED, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch02_mlp_paper"


def build():
    top = [
        {"name": "Concat window", "sub": "64 x 64 -> 4,096", "kind": "backend", "tag": "FLAT"},
        {"name": "Hidden layer", "sub": "4,096 -> 208, ReLU", "kind": "focal", "tag": "FC1"},
        {"name": "Output fc2", "sub": "208 -> 50,257", "kind": "backend", "tag": "FC2"},
    ]
    top_x = [96, 380, 664]
    w, h = 200, 72
    ty, by = 104, 240
    bottom = [
        {"name": "Token ids", "sub": "64-token window, padded", "kind": "input", "tag": "IN"},
        {"name": "Shared table C", "sub": "50,257 x 64 rows", "kind": "backend", "tag": "EMB"},
        {"name": "Next-token dist", "sub": "softmax over 50,257", "kind": "store", "tag": "OUT"},
    ]

    nodes_top = "\n".join(node(x, ty, w, h, **spec) for x, spec in zip(top_x, top))
    nodes_bottom = "\n".join(node(x, by, w, h, **spec) for x, spec in zip(top_x, bottom))

    ty_mid = ty + h // 2
    by_mid = by + h // 2
    arrows = [
        arrow([(top_x[0] + w, ty_mid), (top_x[1], ty_mid)]),
        arrow([(top_x[1] + w, ty_mid), (top_x[2], ty_mid)]),
        arrow([(top_x[0] + w, by_mid), (top_x[1], by_mid)]),
        arrow([(480, by), (480, 208), (196, 208), (196, ty + h)]),
        arrow([(764, ty + h), (764, by)]),
    ]

    body = "\n".join(
        [
            zone(48, 68, 864, 292, "BENGIO ET AL. (2003) FIG. 1, ADAPTED TO CHAPTER 02"),
            *arrows,
            label_h(338, ty_mid, "FLAT"),
            label_h(622, ty_mid, "LOGITS"),
            label_h(338, by_mid, "LOOKUP"),
            label_v(764, 208, "SOFTMAX", side="right"),
            nodes_top,
            nodes_bottom,
            text(56, 400, "WINDOW 64 / EMBED 64 / CONCAT 4,096 / HIDDEN 208 / LOGITS 50,257",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(56, 420, "PARAMS 3,216,448 EMB + 852,176 FC1 + 10,503,713 FC2 = 14,572,337",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(56, 440, "PAPER FIG. 1 DRAWS A TANH HIDDEN LAYER; CHAPTER 02 USES RELU. NO MEASURED BPB ROW YET.",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 496, "ADAPTED FROM FIG. 1 OF BENGIO ET AL. (2003)",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("input", "Input ids"),
                    ("backend", "Lookup or layer"),
                    ("focal", "The chapter 02 MLP"),
                    ("store", "Output distribution"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 02",
        "The Bengio 2003 network, adapted",
        "Adaptation of Figure 1 of Bengio et al. (2003) to the chapter 02 model: "
        "a 64-token window is looked up in a shared 50,257 x 64 table, "
        "concatenated to 4,096 values, mapped through 208 ReLU hidden units, "
        "and projected by fc2 to 50,257 next-token scores via softmax.",
        body,
    )
