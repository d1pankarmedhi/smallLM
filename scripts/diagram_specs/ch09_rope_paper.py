from scripts.diagram_kit import INK, MUTED, SOFT, arrow, legend, node, svg_page, text, zone

SLUG = "ch09-rope-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(56, 168, 144, 72, "q, k pairs", "8 pairs, d=16", tag="IN", kind="input"),
            node(232, 168, 144, 72, "Position angle", "t * 10000^(-j/8)", tag="ANGLE", kind="backend"),
            node(408, 168, 144, 72, "2D rotate", "(ac - bs, as + bc)", tag="ROPE", kind="focal"),
            node(584, 168, 144, 72, "Dot product", "q_t . k_s on t - s", tag="QK", kind="backend"),
            node(760, 168, 144, 72, "Attention", "BPB 0.7999", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        arrow([(200, 204), (232, 204)]),
        arrow([(376, 204), (408, 204)]),
        arrow([(552, 204), (584, 204)]),
        arrow([(728, 204), (760, 204)]),
    ]
    body = "\n".join(
        [
            text(44, 84, "ADAPTED FROM FIG. 1 OF SU ET AL. (2021): 2D PAIR ROTATION",
                 size=8, family="mono", fill=SOFT, anchor="start"),
            zone(40, 100, 880, 152, "ROPE INSIDE EACH HEAD: 16 CHANNELS, 8 PAIRS"),
            *arrows,
            nodes_svg,
            zone(40, 272, 880, 228, "WORKED EXAMPLE AND DISTANCE DEPENDENCE"),
            text(480, 316,
                 "PAIR 0 (j = 0, FREQ 1.0): (1, 0) AT t = 0 STAYS (1, 0); AT t = 1 BECOMES (cos 1, sin 1) = (0.540, 0.841)",
                 size=9, family="mono", fill=INK),
            text(480, 348,
                 "KEY k AT s = 0 STAYS (1, 0), SO THE PAIR CONTRIBUTES 0.540 TO q_1 . k_0 INSTEAD OF 1.0",
                 size=9, family="mono", fill=INK),
            text(480, 380,
                 "AFTER ROTATION THE ANGLE BETWEEN q_t AND k_s IS (t - s) * theta_j: DEPENDS ON DISTANCE",
                 size=9, family="mono", fill=INK),
            text(480, 412,
                 "ONLY q AND k ROTATE; v IS UNTOUCHED. cos^2 + sin^2 = 1 PRESERVES LENGTH.",
                 size=9, family="mono", fill=MUTED),
            text(480, 444,
                 "PARAMS 14,499,409 (-65,536 POSITION TABLE) / VAL BPB 0.7999",
                 size=9, family="mono", fill=MUTED),
            legend(
                [
                    ("input", "Input tensor"),
                    ("backend", "RoPE step"),
                    ("focal", "Pair rotation"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 09",
        "RoPE: rotating adjacent channel pairs",
        "Rotary position embedding rotates adjacent channel pairs of each "
        "query and key inside a head by an angle that grows with position, "
        "so the query-key dot product depends only on token distance.",
        body,
    )
