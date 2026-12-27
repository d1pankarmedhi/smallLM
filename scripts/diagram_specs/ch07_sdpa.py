from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch07_sdpa"


def _row(specs, y=252, h=72):
    xs = [60, 280, 500, 720]
    parts = []
    boxes = []
    for spec, x in zip(specs, xs):
        parts.append(node(x, y, 180, h, **spec))
        boxes.append((x, 180, x + 90))
    return "\n".join(parts), boxes


def build():
    specs = [
        {"name": "Q, K, V", "sub": "batch x heads x T x d", "kind": "input", "tag": "IN"},
        {"name": "Fused SDPA", "sub": "tiled, no score matrix", "kind": "focal", "tag": "KERNEL"},
        {"name": "Attention output", "sub": "63,325 vs 35,963 tok/s", "kind": "backend", "tag": "OUT"},
        {"name": "Logits + BPB", "sub": "match ch04 to 7.7e-7", "kind": "store", "tag": "CHECK"},
    ]
    nodes_svg, boxes = _row(specs)
    y = 288
    arrows = []
    for i in range(3):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "SAME MATH, FUSED KERNEL: BPB 0.8652"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("focal", "Fused kernel"),
                    ("backend", "Layer output"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 07",
        "Fused scaled dot-product attention",
        "The chapter 07 fused attention path: query, key and value tensors go "
        "through a fused scaled_dot_product_attention kernel to an attention "
        "output that runs at 63,325 versus 35,963 tokens per second and matches "
        "chapter 04 logits to 7.7e-7, scoring 0.8652 BPB.",
        body,
    )
