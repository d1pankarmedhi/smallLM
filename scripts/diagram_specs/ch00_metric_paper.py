from scripts.diagram_kit import (
    MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch00_metric_paper"


def build():
    specs = [
        {"name": "Next-token dist", "sub": "p over 50,257", "kind": "input", "tag": "DIST"},
        {"name": "True token", "sub": "probability p", "kind": "backend", "tag": "PICK"},
        {"name": "Log score", "sub": "-log2 p bits", "kind": "backend", "tag": "BITS"},
        {"name": "Average tokens", "sub": "bits per token", "kind": "backend", "tag": "MEAN"},
        {"name": "Bits per byte", "sub": "/ 4.0701 bytes", "kind": "focal", "tag": "BPB"},
    ]
    xs = [56, 232, 408, 584, 760]
    w, h, y = 144, 72, 120
    nodes_top = "\n".join(node(x, y, w, h, **spec) for x, spec in zip(xs, specs))
    arrow_y = y + h // 2
    arrows = []
    for i in range(len(xs) - 1):
        arrows.append(arrow([(xs[i] + w, arrow_y), (xs[i + 1], arrow_y)]))

    baselines = [
        {"name": "Uniform baseline", "sub": "15.62 bits / token = 3.837 BPB", "kind": "store", "tag": "UNIFORM"},
        {"name": "Unigram baseline", "sub": "5.868 nats / token = 2.0799 BPB", "kind": "store", "tag": "UNIGRAM"},
    ]
    bx = [136, 504]
    by, bw, bh = 288, 320, 72
    nodes_bottom = "\n".join(node(x, by, bw, bh, **spec) for x, spec in zip(bx, baselines))

    arrows.append(arrow([(296, 288), (296, 240), (800, 240), (800, 192)]))
    arrows.append(arrow([(664, 288), (664, 256), (864, 256), (864, 192)]))

    body = "\n".join(
        [
            zone(28, 92, 904, 124, "FROM PROBABILITY TO BITS PER BYTE"),
            *arrows,
            label_h(540, 240, "SAME SCALE", color=MUTED),
            nodes_top,
            nodes_bottom,
            text(136, 404, "Uniform: ln(50,257) / ln 2 = 15.62 bits per token -> 3.837 BPB",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(136, 424, "Unigram: Laplace counts -> 5.868 nats per token -> 2.0799 BPB",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(136, 444, "Validation slice: 276,632 tokens, 1,125,927 bytes, 4.0701 bytes per token",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 496, "METHOD: SHANNON (1948), CROSS-ENTROPY AS EXPECTED CODE LENGTH IN BITS",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("input", "Model output"),
                    ("backend", "Metric step"),
                    ("focal", "The BPB conversion"),
                    ("store", "Context-free baseline"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Metric - Chapter 00",
        "From probabilities to bits per byte",
        "The chapter 00 metric mechanism: the model's probability for the true "
        "token becomes a -log2 p bit score, averaged over tokens and divided by "
        "4.0701 bytes per token, with uniform 3.837 and unigram 2.0799 BPB "
        "baselines on the same scale.",
        body,
    )
