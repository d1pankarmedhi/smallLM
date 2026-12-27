from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, text, zone

SLUG = "ch27_speculative_paper"


def build():
    top_specs = [
        {"name": "Context tokens", "sub": "example: A B C D A B", "kind": "input", "tag": "CONTEXT"},
        {"name": "Suffix lookup", "sub": "try 3, then 2, then 1", "kind": "backend", "tag": "MATCH"},
        {"name": "Draft proposal", "sub": "C D, up to 5 tokens", "kind": "focal", "tag": "DRAFT"},
    ]
    top_xs = [80, 368, 656]
    top_y = 156
    top_h = 72
    top_nodes = "\n".join(
        node(x, top_y, 224, top_h, **spec) for x, spec in zip(top_xs, top_specs)
    )
    top_arrows = [arrow([(304, 192), (368, 192)]), arrow([(592, 192), (656, 192)])]
    top_labels = "\n".join(
        [
            label_h(336, 192, "SUFFIX"),
            label_h(624, 192, "DRAFT"),
        ]
    )

    bottom_specs = [
        {"name": "Target forward", "sub": "context + draft, one pass", "kind": "focal", "tag": "VERIFY"},
        {"name": "Compare argmax", "sub": "match, else first miss", "kind": "backend", "tag": "CHECK"},
        {"name": "Output tokens", "sub": "equals greedy decoding", "kind": "store", "tag": "OUT"},
    ]
    bottom_xs = [80, 368, 656]
    bottom_y = 340
    bottom_h = 72
    bottom_nodes = "\n".join(
        node(x, bottom_y, 224, bottom_h, **spec)
        for x, spec in zip(bottom_xs, bottom_specs)
    )
    bottom_arrows = [
        arrow([(304, 376), (368, 376)]),
        arrow([(592, 376), (656, 376)]),
    ]
    bottom_labels = "\n".join(
        [
            label_h(336, 376, "LOGITS"),
            label_h(624, 376, "KEEP"),
        ]
    )

    route = arrow([(768, 228), (768, 276), (192, 276), (192, 340)])
    route_label = label_h(480, 276, "VERIFY")

    body = "\n".join(
        [
            text(
                40,
                92,
                "DRAFT_TOKENS = 5; suffix lengths (3, 2, 1); CPU: 167.21 vs 123.68 tokens/s (naive)",
                size=10,
                anchor="start",
            ),
            zone(28, 112, 904, 140, "DRAFT: FIND AN EARLIER SUFFIX AND COPY WHAT FOLLOWED"),
            zone(28, 298, 904, 148, "VERIFY: ONE TARGET FORWARD CHECKS EVERY DRAFT TOKEN"),
            *top_arrows,
            top_labels,
            route,
            route_label,
            *bottom_arrows,
            bottom_labels,
            top_nodes,
            bottom_nodes,
            text(
                480,
                244,
                "Example: context A B C D A B; suffix A B matches at the start; draft is C D.",
                size=9,
                fill="#4f5d75",
            ),
            text(
                40,
                470,
                "Matches are kept; the first mismatch is replaced by the target argmax and ends the "
                "draft; if all match, one bonus token is appended.",
                size=10,
                anchor="start",
            ),
            text(
                40,
                506,
                "METHOD: LEVIATHAN ET AL. (2023); CHEN ET AL. (2023); SAXENA (2023)",
                size=8,
                family="mono",
                fill="#4f5d75",
                anchor="start",
                ls="0.06em",
            ),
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
        "Mechanism - Chapter 27",
        "Prompt-lookup speculative verification",
        "A suffix lookup on the context drafts up to five tokens, one target forward "
        "checks every drafted position, and the matching prefix plus one correction "
        "reproduces greedy decoding; the measured CPU rate is 167.21 tokens per "
        "second against 123.68 for the naive loop.",
        body,
    )
