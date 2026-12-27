from scripts.diagram_kit import arrow, label_h, legend, linear_row, svg_page, text, zone

SLUG = "ch23-kv-cache"


def build():
    specs = [
        {"name": "Prompt tokens", "sub": "T tokens", "tag": "IN", "kind": "input"},
        {"name": "Prefill", "sub": "one forward over T", "tag": "PREFILL", "kind": "backend"},
        {"name": "KV cache", "sub": "K, V per layer", "tag": "CACHE", "kind": "accent-store"},
        {"name": "Decode step", "sub": "1 token, append", "tag": "DECODE", "kind": "backend"},
        {"name": "Sample next", "sub": "new token", "tag": "SAMPLE", "kind": "store"},
    ]
    nodes_svg, boxes = linear_row(specs, y=224, h=72)
    arrows = [
        arrow([(boxes[i][0] + boxes[i][1], 260), (boxes[i + 1][0], 260)])
        for i in range(4)
    ]
    sample_cx = boxes[4][2]
    decode_cx = boxes[3][2]
    loop_arrow = arrow([(sample_cx, 296), (sample_cx, 384), (decode_cx, 384), (decode_cx, 296)], dashed=True, width=1)
    loop_label = label_h((sample_cx + decode_cx) // 2, 384, "LOOP")
    body = "\n".join(
        [
            zone(28, 168, 904, 160, "PREFILL ONCE, DECODE ONE TOKEN AT A TIME"),
            *arrows,
            loop_arrow,
            loop_label,
            nodes_svg,
            text(480, 448, "Greedy tokens match chapter 04 exactly; the model math is unchanged.", size=10, fill="#4f5d75"),
            legend(
                [
                    ("input", "Prompt input"),
                    ("backend", "Step"),
                    ("accent-store", "KV cache (focal)"),
                    ("store", "Sampled token"),
                    ("line-dashed", "Decode loop"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 23",
        "The KV cache",
        "Prompt tokens pass through one prefill forward over T tokens, their keys and "
        "values are stored per layer in the KV cache, and each decode step appends one new "
        "token and samples the next; the loop matches chapter 04 greedy output exactly.",
        body,
    )
