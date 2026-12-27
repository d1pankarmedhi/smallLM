from scripts.diagram_kit import (
    ACCENT, INK, MUTED, SOFT, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch19-batch-paper"


def micro_card(y, label):
    return "\n".join(
        [
            f'<rect x="56" y="{y}" width="168" height="32" rx="4" fill="rgba(79,93,117,0.10)" '
            f'stroke="{SOFT}" stroke-width="1"/>',
            text(72, y + 21, label, size=9, family="mono", fill=INK, anchor="start"),
        ]
    )


def build():
    cards = [
        micro_card(148, "micro 1: 16 x 512"),
        micro_card(188, "micro 2: 16 x 512"),
        micro_card(228, "micro 3: 16 x 512"),
        micro_card(268, "micro 4: 16 x 512"),
    ]
    stubs = "\n".join(
        [
            f'<line x1="224" y1="{164 + 40 * i}" x2="256" y2="{164 + 40 * i}" '
            f'stroke="{MUTED}" stroke-width="1.2"/>'
            for i in range(4)
        ]
    )
    collector = (
        f'<line x1="256" y1="164" x2="256" y2="284" stroke="{MUTED}" stroke-width="1.2"/>'
    )
    nodes_svg = "\n".join(
        [
            node(288, 188, 184, 72, "Grad sum / 4", sub="sum of 4 micro-gradients", tag="ACCUM", kind="backend"),
            node(520, 188, 184, 72, "Optimizer step", sub="AdamW, once per 4", tag="STEP", kind="focal"),
            node(752, 188, 152, 72, "20M tokens", sub="610 steps", tag="BUDGET", kind="store"),
        ]
    )
    arrows = [
        arrow([(256, 224), (288, 224)]),
        arrow([(472, 224), (520, 224)]),
        arrow([(704, 224), (752, 224)]),
    ]
    labels = [
        label_h(496, 224, "ONCE"),
    ]
    bars = "\n".join(
        [
            f'<rect x="320" y="384" width="480" height="24" fill="rgba(45,49,66,0.16)"/>',
            f'<rect x="320" y="432" width="120" height="24" fill="{ACCENT}"/>',
            text(304, 400, "BATCH 16", size=10, weight=600, fill=INK, anchor="end"),
            text(304, 448, "BATCH 64", size=10, weight=600, fill=INK, anchor="end"),
            text(812, 400, "2,441 STEPS", size=9, family="mono", fill=MUTED, anchor="start"),
            text(452, 448, "610 STEPS", size=9, family="mono", fill=MUTED, anchor="start"),
        ]
    )
    body = "\n".join(
        [
            text(
                40,
                88,
                "METHOD: GOYAL ET AL. (2017); SMITH ET AL. (2018)",
                size=8,
                family="mono",
                fill=SOFT,
                anchor="start",
                ls="0.08em",
            ),
            zone(40, 104, 880, 228, "ONE OUTER STEP: 4 MICRO-BATCHES -> EFFECTIVE BATCH 64"),
            zone(40, 352, 880, 144, "STEPS AT THE SAME 20M-TOKEN BUDGET"),
            stubs,
            collector,
            *arrows,
            *labels,
            nodes_svg,
            *cards,
            text(256, 136, "SUM / 4", size=8, family="mono", fill=MUTED, ls="0.06em"),
            text(
                56,
                318,
                "VAL BPB 1.0596 / 610 STEPS / LR 1e-3 / 544.1 s / 36,737.4 TOKENS/S",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            bars,
            text(
                64,
                480,
                "20,000,000 / (16 x 512 x 4) = 610 STEPS; 20,000,000 / (16 x 512) = 2,441 STEPS",
                size=9,
                family="mono",
                fill=SOFT,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Micro-batch"),
                    ("backend", "Accumulator"),
                    ("focal", "Optimizer step"),
                    ("store", "Budget"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Method - Chapter 19",
        "Gradient accumulation and the step-count trade",
        "Four micro-batches of 16 rows each are averaged into one gradient, so the "
        "optimizer steps once per four micro-batches and reaches an effective batch of "
        "64; on the same 20M-token budget the step count falls from 2,441 to 610 and "
        "val BPB is 1.0596.",
        body,
    )
