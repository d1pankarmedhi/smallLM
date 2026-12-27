from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch26_sampling_paper"


def build():
    pipe_specs = [
        {"name": "Logits", "sub": "(B, 50257)", "kind": "input", "tag": "STEP"},
        {"name": "Rep. penalty", "sub": "push down seen ids", "kind": "backend", "tag": "REPEAT"},
        {"name": "Temperature", "sub": "T; 0 = argmax", "kind": "backend", "tag": "TEMP"},
        {"name": "Top-k / top-p", "sub": "truncate + renorm", "kind": "focal", "tag": "FILTER"},
        {"name": "Sample + append", "sub": "EOS stops the row", "kind": "store", "tag": "DRAW"},
    ]
    pipe_xs = [40, 224, 408, 592, 776]
    pipe_y = 156
    pipe_h = 72
    pipe_nodes = "\n".join(
        node(x, pipe_y, 144, pipe_h, **spec) for x, spec in zip(pipe_xs, pipe_specs)
    )
    pipe_arrows = []
    for i in range(4):
        x1 = pipe_xs[i] + 144
        x2 = pipe_xs[i + 1]
        pipe_arrows.append(arrow([(x1, 192), (x2, 192)]))

    token_specs = [
        {"name": "p 0.50", "sub": "renorm 0.5263", "kind": "backend", "tag": "KEEP"},
        {"name": "p 0.30", "sub": "renorm 0.3158", "kind": "backend", "tag": "KEEP"},
        {"name": "p 0.15", "sub": "renorm 0.1579", "kind": "backend", "tag": "KEEP"},
        {"name": "p 0.05", "sub": "dropped at top-p", "kind": "optional", "tag": "DROP"},
    ]
    token_xs = [52, 276, 500, 724]
    token_y = 332
    token_h = 64
    token_nodes = "\n".join(
        node(x, token_y, 184, token_h, **spec) for x, spec in zip(token_xs, token_specs)
    )

    body = "\n".join(
        [
            text(
                40,
                92,
                "Logits [2.0, 1.0, 0.0]: top prob 0.6652 at T=1.0, 0.8668 at T=0.5",
                size=10,
                anchor="start",
            ),
            zone(28, 112, 904, 140, "DECODE PIPELINE: ONE TOKEN PER STEP"),
            zone(28, 280, 904, 172, "EXAMPLE: TOP-P 0.90 KEEPS 3 OF 4 TOKENS"),
            *pipe_arrows,
            pipe_nodes,
            token_nodes,
            text(
                480,
                428,
                "Cumulative 0.50, 0.80, 0.95; token 4 is dropped before the final softmax, "
                "then the kept 3 sum to 0.95.",
                size=9,
                fill="#4f5d75",
            ),
            text(
                40,
                482,
                "Greedy branch: temperature 0.0 takes argmax directly; top-k and top-p "
                "are skipped; EOS stops the loop when every row ends.",
                size=10,
                anchor="start",
            ),
            text(
                40,
                506,
                "METHOD: HOLTZMAN ET AL. (2020); FAN ET AL. (2018); KESKAR ET AL. (2019)",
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
                    ("optional", "Dropped token"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 26",
        "Decoding controls on one distribution",
        "Logits pass through repetition penalty, temperature, and top-k or top-p "
        "truncation before one multinomial draw; a worked distribution with top-p "
        "0.90 keeps the first three of four tokens and renormalizes them by 0.95, "
        "while temperature 0.0 takes argmax directly.",
        body,
    )
