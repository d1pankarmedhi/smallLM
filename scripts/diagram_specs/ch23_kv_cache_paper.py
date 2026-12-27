from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, text, zone

SLUG = "ch23-kv-cache-paper"


def build():
    nodes_svg = "\n".join(
        [
            # Lane A: recompute the whole window at every step.
            node(48, 120, 180, 72, "Tokens so far", sub="8 .. 107 ids", tag="IN", kind="input"),
            node(276, 120, 200, 72, "Full window", sub="T = 8 .. 107", tag="RERUN", kind="backend"),
            node(524, 120, 180, 72, "Transformer", sub="2 layers, 4 heads", tag="FWD", kind="backend"),
            node(752, 120, 160, 72, "Last logits", sub="sample 1 token", tag="OUT", kind="store"),
            # Lane B: prefill the prompt once, then decode one token at a time.
            node(56, 312, 144, 72, "Prompt", sub="8 tokens", tag="IN", kind="input"),
            node(232, 312, 144, 72, "Prefill", sub="one forward, T=8", tag="PREFILL", kind="backend"),
            node(408, 312, 144, 72, "KV cache", sub="K,V (1,4,S,16)", tag="CACHE", kind="focal"),
            node(584, 312, 144, 72, "Decode", sub="1 token, S keys", tag="DECODE", kind="backend"),
            node(760, 312, 144, 72, "Sample", sub="next token", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        # Lane A arrows.
        arrow([(228, 156), (276, 156)]),
        arrow([(476, 156), (524, 156)]),
        arrow([(704, 156), (752, 156)]),
        # Lane B forward arrows.
        arrow([(200, 348), (232, 348)]),
        arrow([(376, 348), (408, 348)]),
        arrow([(552, 348), (584, 348)]),
        arrow([(728, 348), (760, 348)]),
        # Loop: the sampled token becomes the next decode input.
        arrow([(832, 384), (832, 424), (656, 424), (656, 384)], dashed=True, width=1),
    ]
    body = "\n".join(
        [
            zone(28, 88, 904, 172, "FULL RECOMPUTE PER STEP"),
            zone(28, 276, 904, 220, "KV CACHE: PREFILL ONCE, DECODE ONE TOKEN"),
            *arrows,
            label_h(744, 424, "NEXT TOKEN"),
            nodes_svg,
            text(
                48,
                220,
                "100 windows of 8..107 tokens; 5,750 positions; 8.0851 ms/token, 123.68 tokens/s.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                48,
                240,
                "No cache: each step re-projects every token in the window.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                48,
                452,
                "Prefill 8 tokens + 99 decode steps = 107 positions; 4.4249 ms/token, 225.99 tokens/s.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                48,
                474,
                "Each decode step projects one token and attends over the cached keys and values.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                40,
                508,
                "CPU, random seed-1337 weights, 2 layers, 4 heads, 64 wide, 8-token prompt, 100 new tokens.",
                size=8,
                family="mono",
                anchor="start",
                fill="#4f5d75",
            ),
            legend(
                [
                    ("input", "Prompt or window"),
                    ("backend", "Forward pass"),
                    ("focal", "KV cache (focal)"),
                    ("store", "Logits / sample"),
                    ("line-dashed", "Next-token loop"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism / Chapter 23",
        "Full recompute vs KV cache decoding",
        "Two generation lanes on an 8-token prompt and 100 new tokens: the naive path re-runs "
        "windows of 8 to 107 tokens for 5,750 token positions at 123.68 tokens per second, while "
        "the cache prefills once, appends one key and value per step, and projects 107 positions at "
        "225.99 tokens per second.",
        body,
    )
