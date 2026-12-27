from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, text, zone

SLUG = "ch25_last_logits_paper"


def build():
    train_specs = [
        {"name": "Hidden states", "sub": "(B, T, 128)", "kind": "input", "tag": "BODY"},
        {"name": "lm_head", "sub": "128 -> 50,257", "kind": "backend", "tag": "HEAD"},
        {"name": "Logits / loss", "sub": "(B, T, 50257)", "kind": "store", "tag": "OUT"},
    ]
    train_xs = [116, 380, 644]
    train_y = 168
    train_h = 64
    train_nodes = "\n".join(
        node(x, train_y, 200, train_h, **spec) for x, spec in zip(train_xs, train_specs)
    )
    train_arrows = []
    for i in range(2):
        x1 = train_xs[i] + 200
        x2 = train_xs[i + 1]
        train_arrows.append(arrow([(x1, 200), (x2, 200)]))
    train_label = label_h((316 + 380) // 2, 200, "ALL T")

    gen_specs = [
        {"name": "Hidden states", "sub": "(B, T, 128)", "kind": "input", "tag": "BODY"},
        {"name": "Last row slice", "sub": "hidden[:, -1:, :]", "kind": "focal", "tag": "SLICE"},
        {"name": "lm_head", "sub": "128 -> 50,257", "kind": "focal", "tag": "HEAD"},
        {"name": "Logits", "sub": "(B, 1, 50257)", "kind": "store", "tag": "OUT"},
    ]
    gen_xs = [48, 276, 504, 732]
    gen_y = 340
    gen_h = 64
    gen_nodes = "\n".join(
        node(x, gen_y, 180, gen_h, **spec) for x, spec in zip(gen_xs, gen_specs)
    )
    gen_arrows = []
    for i in range(3):
        x1 = gen_xs[i] + 180
        x2 = gen_xs[i + 1]
        gen_arrows.append(arrow([(x1, 372), (x2, 372)]))
    gen_label = label_h((456 + 504) // 2, 372, "1 ROW")

    body = "\n".join(
        [
            text(
                40,
                96,
                "Head MACs per token at T=512: 512 x 6,432,896 = 3,293,642,752 -> 6,432,896",
                size=10,
                anchor="start",
            ),
            zone(40, 116, 880, 148, "TRAINING: PROJECT ALL T ROWS"),
            zone(40, 288, 880, 168, "GENERATION: PROJECT THE LAST ROW ONLY"),
            *train_arrows,
            train_label,
            *gen_arrows,
            gen_label,
            train_nodes,
            gen_nodes,
            text(
                40,
                484,
                "CPU benchmark (2 layers, width 64, context 128, B=1, greedy): "
                "123.68 -> 210.95 tokens/s; same tokens.",
                size=10,
                anchor="start",
            ),
            text(
                40,
                508,
                "METHOD: RADFORD ET AL. (2019); VASWANI ET AL. (2017)",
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
        "Mechanism - Chapter 25",
        "Projecting only the last hidden row",
        "The training path sends all T hidden rows of shape (B, T, 128) through "
        "lm_head to logits (B, T, 50257), while generation slices the last row to "
        "(B, 1, 128) and projects only that row, cutting head multiply-adds by a "
        "factor of T and raising the measured CPU rate from 123.68 to 210.95 "
        "tokens per second.",
        body,
    )
