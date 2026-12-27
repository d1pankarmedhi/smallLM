from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch27-speculative"


def build():
    specs = [
        {"name": "Context", "sub": "tokens so far", "kind": "input", "tag": "CTX"},
        {"name": "Suffix lookup", "sub": "last 3..1, in history", "kind": "backend", "tag": "MATCH"},
        {"name": "Draft tokens", "sub": "up to 5 proposed", "kind": "backend", "tag": "DRAFT"},
        {"name": "Verify forward", "sub": "one pass, all drafts", "kind": "focal", "tag": "VERIFY"},
        {"name": "Accept prefix", "sub": "match + correction", "kind": "store", "tag": "ACCEPT"},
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
            zone(28, 196, 904, 168, "LOSSLESS UNDER GREEDY"),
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
        "Architecture / Chapter 27",
        "Prompt-lookup speculative decoding",
        "A suffix lookup in the generated context drafts up to five tokens, and "
        "one forward pass verifies every drafted position, accepting the matching "
        "prefix plus one correction so the greedy output is lossless.",
        body,
    )
