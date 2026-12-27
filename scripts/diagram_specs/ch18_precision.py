from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch18-precision"


def build():
    nodes_svg = "\n".join(
        [
            node(60, 236, 180, 72, "Hidden h", sub="B x T x 128", tag="ACT", kind="input"),
            node(280, 236, 180, 72, "Fused linear", sub="128 -> 3 x 128", tag="FUSED", kind="focal"),
            node(500, 236, 180, 72, "Split q, k, v", sub="last dim, 3 x 128", tag="SPLIT", kind="backend"),
            node(720, 236, 180, 72, "Attention", sub="same logits as ch04", tag="ATTN", kind="backend"),
        ]
    )
    arrows = [
        arrow([(240, 272), (280, 272)]),
        arrow([(460, 272), (500, 272)]),
        arrow([(680, 272), (720, 272)]),
    ]
    body = "\n".join(
        [
            zone(28, 180, 904, 168, "ONE FUSED QKV MATMUL"),
            *arrows,
            nodes_svg,
            text(480, 376, "Fused AdamW updates parameter, gradient, and moments in one kernel.", size=10, fill="#4f5d75"),
            text(480, 400, "Val BPB 0.8659; logits identical to chapter 04.", size=10, fill="#4f5d75"),
            legend(
                [
                    ("input", "Hidden state"),
                    ("focal", "Fused matmul"),
                    ("backend", "Same-math layer"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 18",
        "One fused qkv matmul",
        "The hidden state of width 128 passes through one fused linear projection to width "
        "384, is split into q, k, and v, and reaches attention with the same logits as "
        "chapter 04; fused AdamW and a val BPB of 0.8659 are noted.",
        body,
    )
