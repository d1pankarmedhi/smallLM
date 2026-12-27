from scripts.diagram_kit import (
    MUTED, arrow, legend, node, svg_page, text, zone,
)

SLUG = "ch01_bigram_paper"


def build():
    specs = [
        {"name": "Token pairs", "sub": "5,256,022 train tokens", "kind": "input", "tag": "COUNT"},
        {"name": "Sparse rows", "sub": "268,268 pairs stored", "kind": "backend", "tag": "ROWS"},
        {"name": "Backoff smoothing", "sub": "count + alpha*p_uni", "kind": "focal", "tag": "SMOOTH"},
        {"name": "Next-token dist", "sub": "BPB 1.3245", "kind": "store", "tag": "SCORE"},
    ]
    xs = [64, 280, 496, 712]
    w, h, y = 184, 72, 112
    nodes_top = "\n".join(node(x, y, w, h, **spec) for x, spec in zip(xs, specs))
    arrow_y = y + h // 2
    arrows = [arrow([(xs[i] + w, arrow_y), (xs[i + 1], arrow_y)]) for i in range(3)]

    row_specs = [
        {"name": "park", "sub": "c=8,049, p=0.0402", "kind": "backend", "tag": "SEEN"},
        {"name": "bird", "sub": "c=4,839, p=0.0241", "kind": "backend", "tag": "SEEN"},
        {"name": '" the"', "sub": "c=0, p=1.88e-07", "kind": "focal", "tag": "BACKOFF"},
    ]
    rx = [40, 344, 648]
    ry, rw, rh = 272, 272, 72
    nodes_row = "\n".join(node(x, ry, rw, rh, **spec) for x, spec in zip(rx, row_specs))

    body = "\n".join(
        [
            zone(28, 84, 904, 124, "BIGRAM TABLE: COUNT, NORMALIZE, BACK OFF"),
            *arrows,
            nodes_top,
            zone(28, 236, 904, 140, "ONE ROW: PREV = ' THE' (ID 262)"),
            nodes_row,
            text(40, 400, "P(next | prev) = (count(prev, next) + alpha * p_unigram(next)) / (count(prev) + alpha), alpha = 1.0",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 420, "Row total 200,385; 2,918 non-zero next tokens of 50,257. A zero-count token backs off to unigram prior 0.0378, giving p=1.88e-07.",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 496, "METHOD: SHANNON (1948); N-GRAM MODEL FROM JURAFSKY AND MARTIN, SLP3 CH. 3",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("input", "Token stream"),
                    ("backend", "Seen next token"),
                    ("focal", "Smoothed / backed off"),
                    ("store", "Measured score"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Probability - Chapter 01",
        "The bigram table and its backoff",
        "How the chapter 01 bigram turns a sparse pair table into a next-token "
        "distribution: each previous-token row normalizes its counts with alpha "
        "= 1.0, zero-count next tokens fall back to the unigram prior, and one "
        "worked row for prev ' the' shows counts and smoothed probabilities, "
        "with the measured 1.3245 BPB.",
        body,
    )
