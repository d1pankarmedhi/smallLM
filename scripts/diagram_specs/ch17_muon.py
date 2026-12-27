from scripts.diagram_kit import arrow, legend, linear_row, svg_page, text, zone

SLUG = "ch17-muon"


def build():
    specs = [
        {"name": "Gradient G", "sub": "2D hidden matrix", "tag": "GRAD", "kind": "input"},
        {"name": "Momentum buffer", "sub": "smoothed gradient", "tag": "MOM", "kind": "store"},
        {"name": "Newton-Schulz", "sub": "x5, orthogonalize", "tag": "NS5", "kind": "focal"},
        {"name": "Orthogonal update", "sub": "flat spectrum", "tag": "UPDATE", "kind": "backend"},
        {"name": "Muon step", "sub": "lr 0.02", "tag": "STEP", "kind": "backend"},
    ]
    nodes_svg, boxes = linear_row(specs, y=252, h=72)
    arrows = [
        arrow([(boxes[i][0] + boxes[i][1], 288), (boxes[i + 1][0], 288)])
        for i in range(4)
    ]
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "MUON ON THE 2-D HIDDEN MATRICES"),
            *arrows,
            nodes_svg,
            text(480, 404, "AdamW keeps the embedding, output head, and 1-D parameters.", size=10, fill="#4f5d75"),
            text(480, 428, "Val BPB 0.7679: the best single change measured.", size=10, fill="#4f5d75"),
            legend(
                [
                    ("input", "Gradient input"),
                    ("store", "Momentum state"),
                    ("focal", "Newton-Schulz x5"),
                    ("backend", "Muon update"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Flow / Chapter 17b",
        "The Muon update path",
        "Five-step Muon update: a 2-D hidden-matrix gradient is smoothed into a momentum "
        "buffer, orthogonalized with five Newton-Schulz steps, and applied at learning rate "
        "0.02 while AdamW keeps the embedding, output head, and 1-D parameters, reaching the "
        "best single-change val BPB of 0.7679.",
        body,
    )
