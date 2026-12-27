from scripts.diagram_kit import ACCENT, INK, MUTED, svg_page, text, zone

SLUG = "ch12-shape-paper"


def _stack(x, w, layers, layer_h, gap, y0):
    parts = []
    stroke = "rgba(45,49,66,0.30)"
    fill = "rgba(45,49,66,0.08)"
    for i in range(layers):
        y = y0 + i * (layer_h + gap)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{layer_h}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="0.8"/>'
        )
    return "\n".join(parts)


def _stats(x, lines):
    out = []
    for y, label, size, fill in lines:
        out.append(text(x, y, label, size=size, family="mono", fill=fill, anchor="start"))
    return "\n".join(out)


def build():
    left_stack = _stack(76, 200, 8, 36, 8, 140)
    right_stack = _stack(536, 150, 43, 6, 2, 140)
    right_outline = (
        f'<rect x="528" y="132" width="166" height="358" rx="6" fill="none" '
        f'stroke="{ACCENT}" stroke-width="1.2"/>'
    )
    left_stats = _stats(
        304,
        [
            (164, "197,888 WEIGHTS", 9, MUTED),
            (182, "PER BLOCK", 8, MUTED),
            (236, "VAL BPB 0.8665", 11, INK),
            (264, "35,963 TOK/S", 10, INK),
            (290, "556 s WALL", 10, INK),
            (316, "14,564,945 PARAMS", 9, MUTED),
        ],
    )
    right_stats = _stats(
        714,
        [
            (164, "111,552 WEIGHTS", 9, MUTED),
            (182, "PER BLOCK", 8, MUTED),
            (236, "VAL BPB 0.8112", 11, ACCENT),
            (264, "9,822 TOK/S", 10, INK),
            (290, "2036 s WALL", 10, INK),
            (316, "14,545,681 PARAMS", 9, MUTED),
        ],
    )
    body = "\n".join(
        [
            text(
                480,
                66,
                "METHOD: DEEP AND THIN SHAPE FROM MOBILELLM (LIU ET AL., 2024) / KAPLAN ET AL. (2020)",
                size=8,
                family="mono",
                fill=MUTED,
            ),
            zone(40, 96, 420, 412, "WIDE: 8 LAYERS x WIDTH 128"),
            zone(500, 96, 420, 412, "DEEP: 43 LAYERS x WIDTH 96"),
            left_stack,
            right_stack,
            right_outline,
            left_stats,
            right_stats,
            text(
                480,
                548,
                "SAME ~14.5M BUDGET: 14,564,945 VS 14,545,681 PARAMS / BPB 0.8112 VS 0.8665 / 9,822 VS 35,963 TOK/S",
                size=9,
                family="mono",
                fill=INK,
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Paper mechanism - Chapter 12",
        "Width versus depth at a fixed 14.5M budget",
        "Two layer stacks at about 14.5 million parameters: eight wide blocks of "
        "width 128 with 0.8665 BPB and 35,963 tokens per second, and 43 thin blocks "
        "of width 96 with 0.8112 BPB and 9,822 tokens per second.",
        body,
    )
