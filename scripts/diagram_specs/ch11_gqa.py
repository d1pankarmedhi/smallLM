from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch11-gqa"
W = 128
H = 72
Y = 252
ARROW_Y = Y + H // 2
XS = [40, 228, 416, 604, 792]


def build():
    specs = [
        {"name": "8 Q heads", "sub": "n_head = 8", "tag": "Q", "kind": "input"},
        {"name": "2 groups", "sub": "4 Q heads each", "tag": "GROUP", "kind": "backend"},
        {"name": "2 K/V heads", "sub": "n_kv_head = 2", "tag": "GQA", "kind": "focal"},
        {"name": "Repeat x4", "sub": "for the matmul", "tag": "REPEAT", "kind": "backend"},
        {"name": "Attention", "sub": "BPB 0.8826", "tag": "OUT", "kind": "store"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    arrows = []
    labels = []
    for i, caption in enumerate(["GROUP", "SHARE", "REPEAT", "ATTEND"]):
        x1 = XS[i] + W
        x2 = XS[i + 1]
        focal = i == 1
        arrows.append(
            arrow(
                [(x1, ARROW_Y), (x2, ARROW_Y)],
                color=ACCENT if focal else MUTED,
                marker="arrow-accent" if focal else "arrow",
            )
        )
        labels.append(
            label_h((x1 + x2) // 2, ARROW_Y, caption, color=ACCENT if focal else MUTED)
        )
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "GROUPED-QUERY ATTENTION"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                44,
                420,
                "PARAMS 14,368,337 / KV CACHE 4x SMALLER / BPB +0.0161 VS CH04",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Query heads"),
                    ("backend", "GQA step"),
                    ("focal", "Shared K/V heads"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 11",
        "GQA: fewer key and value heads",
        "Eight query heads are split into two groups of four that share two key "
        "and value heads, the tensors are repeated for the matrix product, and "
        "attention runs over them with a four times smaller KV cache.",
        body,
    )
