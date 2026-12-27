from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch24-static-cache"


def build():
    specs = [
        {"name": "Alloc buffer", "sub": "once, (B,H,512,d)", "kind": "input", "tag": "ALLOC"},
        {"name": "Write k, v at pos", "sub": "slice store, in place", "kind": "focal", "tag": "WRITE"},
        {"name": "Read prefix", "sub": "slots 0..S", "kind": "backend", "tag": "READ"},
        {"name": "Mask unused tail", "sub": "fill -inf past S", "kind": "backend", "tag": "MASK"},
        {"name": "Attention out", "sub": "identical to ch23", "kind": "store", "tag": "OUT"},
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
            zone(28, 196, 904, 168, "STATIC CACHE, NO TORCH.CAT"),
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
        "Architecture / Chapter 24",
        "Static preallocated cache",
        "One fixed KV buffer per layer is allocated once and written in place at "
        "the current position, then the valid prefix is read and the unused tail "
        "is masked before attention, so no torch.cat runs and the tokens match "
        "chapter 23.",
        body,
    )
