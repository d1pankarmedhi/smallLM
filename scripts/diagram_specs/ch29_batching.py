from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch29-batching"


def build():
    specs = [
        {"name": "Batch of B", "sub": "prompts at once", "kind": "input", "tag": "INPUT"},
        {"name": "Forward step", "sub": "one pass for B rows", "kind": "backend", "tag": "STEP"},
        {"name": "Per-row sample", "sub": "one token per row", "kind": "backend", "tag": "SAMPLE"},
        {"name": "Finished mask", "sub": "freeze rows at EOS", "kind": "backend", "tag": "MASK"},
        {"name": "Stop all done", "sub": "or max_new_tokens", "kind": "focal", "tag": "STOP"},
    ]
    nodes_svg, boxes = linear_row(specs, y=252, h=72)
    y = 288
    arrows = []
    for i in range(4):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "GREEDY MATCHES PER-ROW BASELINE"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Pipeline step"),
                    ("focal", "Focal step"),
                    ("store", "Output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 29",
        "Batched generation",
        "A batch of B prompts shares one forward pass per step with per-row "
        "sampling, and a finished mask freezes rows that hit EOS until every row "
        "is done, so greedy decoding matches the per-row baseline.",
        body,
    )
