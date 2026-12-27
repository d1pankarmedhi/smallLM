from scripts.diagram_kit import (
    MUTED, arrow, label_h, legend, node, svg_page, text,
)

SLUG = "ch04_transformer_paper"


def build():
    row1_y, row2_y, row3_y = 104, 240, 392
    h = 72
    row1 = [
        (40, 120, {"name": "Input x", "sub": "(B, T, 128)", "kind": "input", "tag": "IN"}),
        (200, 112, {"name": "LayerNorm", "sub": "pre-norm", "kind": "backend", "tag": "LN1"}),
        (352, 160, {"name": "8-head attn", "sub": "head_dim 16, causal", "kind": "focal", "tag": "MHA"}),
        (552, 120, {"name": "Add", "sub": "x + attn", "kind": "backend", "tag": "RES"}),
    ]
    row2 = [
        (552, 120, {"name": "LayerNorm", "sub": "pre-norm", "kind": "backend", "tag": "LN2"}),
        (352, 160, {"name": "MLP 4x ReLU", "sub": "128 -> 512 -> 128", "kind": "focal", "tag": "FFN"}),
        (200, 120, {"name": "Add", "sub": "x + mlp", "kind": "backend", "tag": "RES"}),
    ]
    row3 = [
        (180, 120, {"name": "Final LN", "sub": "ln_f", "kind": "backend", "tag": "LN"}),
        (344, 184, {"name": "Output head", "sub": "128 -> 50,257 logits", "kind": "store", "tag": "HEAD"}),
    ]

    nodes = []
    nodes.append("\n".join(node(x, row1_y, w, h, **s) for x, w, s in row1))
    nodes.append("\n".join(node(x, row2_y, w, h, **s) for x, w, s in row2))
    nodes.append("\n".join(node(x, row3_y, w, h, **s) for x, w, s in row3))

    a_mid = row1_y + h // 2
    b_mid = row2_y + h // 2
    c_mid = row3_y + h // 2
    arrows = [
        arrow([(160, a_mid), (200, a_mid)]),
        arrow([(312, a_mid), (352, a_mid)]),
        arrow([(512, a_mid), (552, a_mid)]),
        arrow([(100, row1_y), (100, 72), (612, 72), (612, row1_y)]),
        arrow([(612, row1_y + h), (612, row2_y)]),
        arrow([(672, a_mid), (704, a_mid), (704, 348), (292, 348), (292, row2_y + h)]),
        arrow([(552, b_mid), (512, b_mid)]),
        arrow([(352, b_mid), (320, b_mid)]),
        arrow([(240, row2_y + h), (240, row3_y)]),
        arrow([(300, c_mid), (344, c_mid)]),
    ]

    body = "\n".join(
        [
            *arrows,
            label_h(356, 72, "RESIDUAL", color=MUTED),
            label_h(498, 348, "RESIDUAL", color=MUTED),
            *nodes,
            text(572, 408, "LOGITS (B, T, 50,257)", size=9, family="mono", fill=MUTED, anchor="start"),
            text(572, 428, "8 BLOCKS x THIS BLOCK", size=9, family="mono", fill=MUTED, anchor="start"),
            text(572, 448, "8 HEADS x HEAD_DIM 16", size=9, family="mono", fill=MUTED, anchor="start"),
            text(572, 468, "PARAMS 14,564,945 / BPB 0.8665", size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 496, "ADAPTED FROM FIG. 1 OF VASWANI ET AL. (2017), DECODER SIDE, PRE-LN VARIANT",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("input", "Input stream"),
                    ("backend", "Sublayer or add"),
                    ("focal", "Attention and MLP"),
                    ("store", "Output projection"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 04",
        "One pre-LN decoder block",
        "The chapter 04 pre-norm decoder block drawn after the decoder side of "
        "Figure 1 of Vaswani et al. (2017): input x of shape (B, T, 128) goes "
        "through LayerNorm and eight-head causal attention, returns via a "
        "residual add, then LayerNorm and a 4x ReLU MLP and a second residual, "
        "before final LayerNorm and the output head; 14,564,945 parameters and "
        "0.8665 BPB.",
        body,
    )
