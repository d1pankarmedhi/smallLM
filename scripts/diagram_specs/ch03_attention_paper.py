from scripts.diagram_kit import (
    ACCENT, INK, MUTED, PAPER, arrow, legend, node, svg_page, text,
)

SLUG = "ch03_attention_paper"


def _causal_grid(x0, y0):
    """8 x 8 causal mask: lower triangle (j <= i) kept, upper right masked."""
    parts = []
    for i in range(8):
        for j in range(8):
            x = x0 + j * 20
            y = y0 + i * 20
            if j <= i:
                fill, stroke = "rgba(191,69,32,0.14)", ACCENT
            else:
                fill, stroke = "rgba(45,49,66,0.04)", "rgba(45,49,66,0.18)"
            parts.append(
                f'<rect x="{x}" y="{y}" width="18" height="18" rx="2" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="0.8"/>'
            )
    for k in range(8):
        parts.append(
            text(x0 + k * 20 + 9, y0 - 8, str(k), size=8, family="mono", fill=MUTED)
        )
        parts.append(
            text(x0 - 8, y0 + k * 20 + 13, str(k), size=8, family="mono", fill=MUTED, anchor="end")
        )
    return parts


def build():
    specs = [
        {"name": "q and k", "sub": "(2, 8, 128)", "kind": "input", "tag": "IN"},
        {"name": "Scores", "sub": "q k^T / sqrt(128)", "kind": "backend", "tag": "QK"},
        {"name": "Causal mask", "sub": "j > i -> -inf", "kind": "focal", "tag": "MASK"},
        {"name": "Softmax", "sub": "rows sum to 1", "kind": "backend", "tag": "SOFT"},
        {"name": "Weights @ v", "sub": "(2, 8, 128)", "kind": "backend", "tag": "MIX"},
        {"name": "Attention out", "sub": "dropout, out_proj", "kind": "store", "tag": "OUT"},
    ]
    xs = [48, 196, 344, 492, 640, 788]
    w, h, y = 124, 72, 104
    nodes_svg = "\n".join(node(x, y, w, h, **spec) for x, spec in zip(xs, specs))
    arrow_y = y + h // 2
    arrows = [arrow([(xs[i] + w, arrow_y), (xs[i + 1], arrow_y)]) for i in range(5)]

    gx, gy = 128, 248
    grid = _causal_grid(gx, gy)
    body = "\n".join(
        [
            *arrows,
            *grid,
            nodes_svg,
            text(gx, 208, "CAUSAL TRIANGLE, T = 8: QUERY i DOWN, KEY j ACROSS",
                 size=8, family="mono", fill=MUTED, anchor="start", ls="0.10em"),
            text(360, 268, "CELL (i, j) KEPT WHEN j <= i", size=9, family="mono", fill=INK, anchor="start"),
            text(360, 288, "LOWER TRIANGLE: 36 OF 64 CELLS KEPT", size=9, family="mono", fill=ACCENT, anchor="start"),
            text(360, 308, "UPPER RIGHT: 28 MASKED TO -INF, WEIGHT 0", size=9, family="mono", fill=MUTED, anchor="start"),
            text(360, 328, "ROW 0 KEEPS 1 CELL; ROW 7 KEEPS 8", size=9, family="mono", fill=MUTED, anchor="start"),
            text(360, 348, "SCORES: (2, 8, 8) PER BATCH AND HEAD", size=9, family="mono", fill=MUTED, anchor="start"),
            text(360, 380, "ONE HEAD, d = 128, NO RESIDUAL OR NORM", size=9, family="mono", fill=MUTED, anchor="start"),
            text(360, 400, "PARAMS 12,998,097; NO MEASURED BPB ROW YET", size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 496, "ADAPTED FROM FIG. 2 (LEFT) OF VASWANI ET AL. (2017); CAUSAL MASK ADDED",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("input", "Query and key"),
                    ("backend", "Attention step"),
                    ("focal", "Causal mask"),
                    ("store", "Attention output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Attention - Chapter 03",
        "Scaled dot-product attention with a causal mask",
        "Redraw of the scaled dot-product attention block from Figure 2 of "
        "Vaswani et al. (2017) with the chapter 03 causal mask added: q, k and "
        "v have shape (2, 8, 128), scores q k^T / sqrt(128) are masked to -inf "
        "where j > i, softmaxed over each row, and mixed with v; the 8 x 8 "
        "triangle keeps 36 of 64 cells.",
        body,
    )
