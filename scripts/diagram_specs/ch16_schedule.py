from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch16-schedule"
W = 176
H = 72
Y = 252
ARROW_Y = Y + H // 2
XS = [44, 276, 508, 740]


def build():
    specs = [
        {"name": "Scaled init", "sub": "1 / sqrt(2 * n_layer)", "tag": "INIT", "kind": "backend"},
        {"name": "Warmup", "sub": "150 steps, linear", "tag": "WARM", "kind": "backend"},
        {"name": "LR decay", "sub": "cosine or WSD, min 1e-4", "tag": "SCHED", "kind": "focal"},
        {"name": "Token budget", "sub": "20M tokens, BPB 0.8465", "tag": "BUDGET", "kind": "store"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    arrows = []
    labels = []
    for i, caption in enumerate(["STEP 0", "WARMUP", "DECAY"]):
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
            zone(28, 196, 904, 168, "TRAINING RECIPE"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                44,
                420,
                "PARAMS 14,564,945 / BPB 0.8465 / 0.0200 BELOW CH04, SAME PARAMS",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("backend", "Training stage"),
                    ("focal", "Schedule under test"),
                    ("store", "Budget and score"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 16",
        "Initialization and schedule",
        "Training flow of the chapter 16 recipe: residual projections start "
        "scaled down, a 150-step linear warmup leads into the focal cosine or "
        "WSD learning-rate decay, and the run ends at the 20M-token budget.",
        body,
    )
