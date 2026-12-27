from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch20-pipeline"


def build():
    nodes_svg = "\n".join(
        [
            node(64, 156, 200, 72, "200k tokens", sub="TinyStories slice", tag="OLD", kind="input"),
            node(340, 156, 240, 72, "199,744 windows", sub="10.78 s, 1068 MB", tag="OPT", kind="optional"),
            node(64, 312, 200, 72, "Flat token tensor", sub="0.0 s, 0.3 MB", tag="NEW", kind="input"),
            node(340, 312, 240, 72, "Slice random windows", sub="on the fly in next()", tag="FOCAL", kind="focal"),
            node(680, 312, 200, 72, "Batch 32", sub="7,844 batches/s", tag="BATCH", kind="store"),
        ]
    )
    arrows = [
        arrow([(264, 192), (340, 192)]),
        arrow([(264, 348), (340, 348)]),
        arrow([(580, 348), (680, 348)]),
    ]
    body = "\n".join(
        [
            zone(28, 112, 904, 140, "OLD: MATERIALIZE EVERY WINDOW"),
            zone(28, 268, 904, 140, "NEW: SLICE WINDOWS ON THE FLY"),
            zone(28, 424, 904, 84, "DATALOADER WORKERS"),
            *arrows,
            nodes_svg,
            text(480, 466, "Batches/s by worker count - 0: 2,506   2: 22   4: 16", size=10, family="mono", fill="#4f5d75"),
            text(480, 488, "Same 64 batches; worker startup and queue overhead dominate.", size=10, fill="#4f5d75"),
            legend(
                [
                    ("input", "Token input"),
                    ("optional", "Old materialized"),
                    ("focal", "Slice on the fly"),
                    ("store", "Batch output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 20",
        "The input pipeline",
        "Two ways to feed the same 200,000-token slice: materializing 199,744 windows takes "
        "10.78 s and 1068 MB, while a flat token tensor slices random windows on the fly at "
        "7,844 batches per second; DataLoader workers drop from 2,506 to 22 and 16 batches "
        "per second.",
        body,
    )
