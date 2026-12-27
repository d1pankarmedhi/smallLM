from scripts.diagram_kit import (
    INK, MUTED, SOFT, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch17-muon-paper"


def bar(x, y, w, h, fill):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>'


def build():
    nodes_svg = "\n".join(
        [
            node(44, 152, 140, 72, "Gradient G", sub="48 hidden matrices", tag="2D", kind="input"),
            node(208, 152, 184, 72, "Momentum + Nesterov", sub="buf = 0.95 * buf + G", tag="MIX", kind="store"),
            node(416, 152, 152, 72, "Newton-Schulz x5", sub="singular values -> 1", tag="NS", kind="focal"),
            node(592, 152, 160, 72, "Rectangular scale", sub="sqrt(max(1, r/c))", tag="SHAPE", kind="backend"),
            node(776, 152, 128, 72, "Muon step", sub="lr 0.02", tag="STEP", kind="backend"),
            node(544, 352, 184, 72, "AdamW group", sub="12,931,328 + 60,753", tag="ADAMW", kind="store"),
            node(776, 352, 128, 72, "Muon group", sub="1,572,864 params", tag="MUON", kind="focal"),
        ]
    )
    arrows = [
        arrow([(184, 188), (208, 188)]),
        arrow([(392, 188), (416, 188)]),
        arrow([(568, 188), (592, 188)]),
        arrow([(752, 188), (776, 188)]),
        arrow([(840, 224), (840, 352)]),
        arrow([(176, 392), (224, 392)]),
    ]
    labels = [
        label_v(840, 300, "APPLY", side="right"),
        label_h(200, 392, "x5"),
    ]
    bars_left = [
        bar(72, 352, 8, 80, MUTED),
        bar(88, 376, 8, 56, MUTED),
        bar(104, 396, 8, 36, MUTED),
        bar(120, 412, 8, 20, MUTED),
        bar(136, 420, 8, 12, MUTED),
    ]
    bars_right = [bar(x, 384, 8, 48, INK) for x in (248, 264, 280, 296, 312)]

    body = "\n".join(
        [
            text(
                40,
                88,
                "METHOD: JORDAN (2024); RECTANGULAR SCALE: LIU ET AL. (2025)",
                size=8,
                family="mono",
                fill=SOFT,
                anchor="start",
                ls="0.08em",
            ),
            zone(40, 104, 880, 168, "MUON UPDATE ON THE 2-D HIDDEN MATRICES"),
            zone(40, 288, 464, 200, "ORTHOGONALIZE THE UPDATE"),
            zone(520, 288, 400, 200, "WHO GETS MUON, WHO KEEPS ADAMW"),
            *arrows,
            *labels,
            nodes_svg,
            text(64, 322, "SVD: G = U S V^T -> U V^T", size=9, family="mono", fill=MUTED, anchor="start"),
            *bars_left,
            *bars_right,
            text(108, 452, "BEFORE: UNEVEN", size=8, family="mono", fill=MUTED),
            text(284, 452, "AFTER: ALL 1", size=8, family="mono", fill=MUTED),
            text(64, 474, "UV^T: one equal-size step in every direction", size=9, fill=MUTED, anchor="start"),
            text(544, 324, "AdamW: embed + head (wd 0.1), 1-D (wd 0)", size=9, family="mono", fill=MUTED, anchor="start"),
            text(544, 456, "VAL BPB 0.7679 / 653.1 s / 30,617.5 TOKENS/S", size=9, family="mono", fill=MUTED, anchor="start"),
            text(544, 476, "14,564,945 PARAMS TOTAL", size=9, family="mono", fill=SOFT, anchor="start"),
            legend(
                [
                    ("input", "Gradient"),
                    ("store", "Momentum and AdamW group"),
                    ("focal", "Newton-Schulz and Muon group"),
                    ("backend", "Scale and step"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Method - Chapter 17b",
        "Muon: orthogonalized momentum on hidden matrices",
        "A hidden-matrix gradient is smoothed with Nesterov momentum, orthogonalized "
        "with five Newton-Schulz steps so every singular value moves toward 1, scaled "
        "for its rectangular shape, and applied at learning rate 0.02 while AdamW keeps "
        "the embedding, head, and 1-D parameters.",
        body,
    )
