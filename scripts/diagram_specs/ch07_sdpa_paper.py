from scripts.diagram_kit import (
    INK, MUTED, SOFT, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch07-sdpa-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(64, 144, 160, 72, "Q block", "rows of Q, d=16", tag="Q", kind="input"),
            node(64, 336, 160, 72, "K, V block", "columns of K, V", tag="KV", kind="input"),
            node(288, 240, 160, 72, "Score tile S", "Q_i @ K_j^T / 4", tag="TILE", kind="focal"),
            node(512, 240, 160, 72, "Online softmax", "new max, rescale", tag="SOFTMAX", kind="focal"),
            node(736, 240, 160, 72, "Output acc O", "rescale, add PV", tag="ACC", kind="store"),
            node(512, 400, 160, 64, "Running m, l", "max and sum", tag="STATE", kind="store"),
        ]
    )
    arrows = [
        arrow([(224, 180), (256, 180), (256, 272), (288, 272)]),
        arrow([(224, 372), (240, 372), (240, 296), (288, 296)]),
        arrow([(448, 276), (512, 276)]),
        arrow([(672, 276), (736, 276)]),
        arrow([(592, 312), (592, 400)]),
    ]
    labels = [
        label_v(256, 226, "QUERY", side="right"),
        label_v(240, 336, "KEYS", side="right"),
        label_h(480, 276, "S TILE"),
        label_h(704, 276, "UPDATE"),
        label_v(592, 356, "M, L", side="right"),
    ]
    body = "\n".join(
        [
            text(44, 84,
                 "ADAPTED FROM FIG. 1 OF DAO ET AL. (2022); ONLINE SOFTMAX: MILAKOV AND GIMELSHEIN (2018)",
                 size=8, family="mono", fill=SOFT, anchor="start"),
            zone(40, 100, 880, 392, "ONE TILE PER ITERATION: NO T x T MATRIX"),
            *arrows,
            *labels,
            nodes_svg,
            text(480, 510,
                 "63,325 TOK/S VS 35,963 / BPB 0.8652 / PARAMS 14,564,945",
                 size=9, family="mono", fill=MUTED),
            legend(
                [
                    ("input", "HBM block"),
                    ("focal", "Tiled attention core"),
                    ("store", "Running state / output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 07",
        "Tiled attention with online softmax",
        "Tiled attention processes one Q block against one K, V block at a "
        "time, updating the running max and sum and rescaling the output "
        "accumulator without storing the T by T attention matrix.",
        body,
    )
