from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch19-batch"


def build():
    nodes_svg = "\n".join(
        [
            node(60, 236, 180, 72, "Micro-batches", sub="4 x 16 rows", tag="DATA", kind="input"),
            node(280, 236, 180, 72, "Accumulate grads", sub="mean over 4", tag="ACCUM", kind="store"),
            node(500, 236, 180, 72, "Optimizer step", sub="once per 4 batches", tag="STEP", kind="focal"),
            node(720, 236, 180, 72, "Weight update", sub="610 steps, was 2441", tag="UPDATE", kind="backend"),
        ]
    )
    arrows = [
        arrow([(240, 272), (280, 272)]),
        arrow([(460, 272), (500, 272)]),
        arrow([(680, 272), (720, 272)]),
    ]
    body = "\n".join(
        [
            zone(28, 180, 904, 168, "EFFECTIVE BATCH 64, SAME 20M TOKENS"),
            *arrows,
            nodes_svg,
            text(480, 376, "20M tokens, seed 1; val BPB 1.0596 against a 0.8665 baseline.", size=10, fill="#4f5d75"),
            legend(
                [
                    ("input", "Micro-batch input"),
                    ("store", "Accumulated gradient"),
                    ("focal", "Optimizer step"),
                    ("backend", "Weight update"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 19",
        "Gradient accumulation",
        "Four micro-batches of 16 rows are averaged into one gradient, the optimizer steps "
        "once per group for 610 steps instead of 2441 on the same 20M-token budget, and the "
        "run reaches a val BPB of 1.0596.",
        body,
    )
