from scripts.diagram_kit import arrow, label_v, legend, node, svg_page, text, zone

SLUG = "ch29_batching_paper"


def build():
    row_specs_top = [
        {"name": "Row 0", "sub": "samples a token", "kind": "backend", "tag": "ROW"},
        {"name": "Row 1", "sub": "samples a token", "kind": "backend", "tag": "ROW"},
        {"name": "Row 2", "sub": "samples EOS", "kind": "focal", "tag": "EOS"},
        {"name": "Row 3", "sub": "samples a token", "kind": "backend", "tag": "ROW"},
    ]
    row_specs_bottom = [
        {"name": "Row 0", "sub": "continues", "kind": "backend", "tag": "ROW"},
        {"name": "Row 1", "sub": "continues", "kind": "backend", "tag": "ROW"},
        {"name": "Row 2", "sub": "token = eos_id", "kind": "focal", "tag": "EOS"},
        {"name": "Row 3", "sub": "continues", "kind": "backend", "tag": "ROW"},
    ]
    xs = [60, 280, 500, 720]
    centers = [150, 370, 590, 810]
    top_y = 168
    bottom_y = 324
    w = 180
    h = 72
    top_nodes = "\n".join(
        node(x, top_y, w, h, **spec) for x, spec in zip(xs, row_specs_top)
    )
    bottom_nodes = "\n".join(
        node(x, bottom_y, w, h, **spec) for x, spec in zip(xs, row_specs_bottom)
    )
    flows = "\n".join(
        arrow([(cx, top_y + h), (cx, bottom_y)]) for cx in centers
    )
    mask_label = label_v(590, (top_y + h + bottom_y) // 2, "MASK", side="right")

    body = "\n".join(
        [
            text(
                40,
                92,
                "First step: hidden (4, 8, 128) -> one forward -> four next tokens "
                "from logits (4, 50257).",
                size=10,
                anchor="start",
            ),
            zone(28, 112, 904, 340, "WORKED EXAMPLE: B = 4 ROWS, ROW 2 EMITS EOS AT STEP 5"),
            text(
                260,
                152,
                "STEP 5: SAMPLE",
                size=9,
                family="mono",
                fill="#4f5d75",
                ls="0.06em",
            ),
            text(
                260,
                308,
                "STEP 6: MASK + APPEND",
                size=9,
                family="mono",
                fill="#4f5d75",
                ls="0.06em",
            ),
            flows,
            mask_label,
            top_nodes,
            bottom_nodes,
            text(
                480,
                432,
                "Row 2 keeps eos_id in its prefix; one forward per step reads the batch once; "
                "shapes stay (B, T + 1).",
                size=9,
                fill="#4f5d75",
            ),
            text(
                40,
                482,
                "Bench (CPU, B = 1 only): 5.9779 ms/token, 167.28 tokens/s; "
                "no B > 1 throughput row in inference_bench.json.",
                size=10,
                anchor="start",
            ),
            text(
                40,
                508,
                "METHOD: YU ET AL. (2022); KWON ET AL. (2023)",
                size=8,
                family="mono",
                fill="#4f5d75",
                anchor="start",
                ls="0.06em",
            ),
            legend(
                [
                    ("backend", "Continuing row"),
                    ("focal", "EOS row"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 29",
        "Per-row finished mask in a batch",
        "A batch of four rows advances through one shared forward pass per step; "
        "when row 2 emits EOS at step 5, the finished mask overwrites its token "
        "with eos_id at step 6 while rows 0, 1 and 3 continue, keeping shapes "
        "fixed and matching greedy per-row output.",
        body,
    )
