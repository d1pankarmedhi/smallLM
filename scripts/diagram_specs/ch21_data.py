from scripts.diagram_kit import FONT_MONO, INK, MUTED, PAPER, text, svg_page

SLUG = "ch21-data"

BARS = [
    ("10%", 1.8038, False),
    ("25%", 1.6449, False),
    ("50%", 1.5452, False),
    ("100%", 1.4783, True),
    ("100% x2", 1.5011, False),
    ("100% x4", 1.5252, False),
]

PLOT_LEFT = 96
PLOT_RIGHT = 916
PLOT_TOP = 80
BASELINE = 488
AXIS_MAX = 2.0
PITCH = 128
BAR_W = 72


def build():
    scale = (BASELINE - PLOT_TOP) / AXIS_MAX
    parts = []
    # Rotated y-axis title, matching the bar-chart reference.
    parts.append(
        f'<text transform="rotate(-90 48 284)" x="48" y="284" fill="{MUTED}" font-size="7" '
        f'font-family="{FONT_MONO}" text-anchor="middle" letter-spacing="0.14em">BIGRAM BPB</text>'
    )
    # Gridlines at 0.5 steps; the baseline carries the 0 line.
    for tick in (0.5, 1.0, 1.5, 2.0):
        ty = round(BASELINE - tick * scale, 1)
        parts.append(
            f'<line x1="{PLOT_LEFT}" y1="{ty}" x2="{PLOT_RIGHT}" y2="{ty}" '
            f'stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
        )
    # Y axis and X baseline.
    parts.append(
        f'<line x1="{PLOT_LEFT}" y1="{PLOT_TOP}" x2="{PLOT_LEFT}" y2="{BASELINE}" '
        f'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{PLOT_LEFT}" y1="{BASELINE}" x2="{PLOT_RIGHT}" y2="{BASELINE}" '
        f'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )
    # Y tick labels.
    for tick, label in ((2.0, "2.0"), (1.5, "1.5"), (1.0, "1.0"), (0.5, "0.5"), (0.0, "0")):
        ty = round(BASELINE - tick * scale, 1)
        parts.append(text(84, ty + 4, label, size=8, family="mono", anchor="end", fill=MUTED))
    # Bars and their labels.
    for index, (category, value, focal) in enumerate(BARS):
        x = 148 + index * PITCH
        top = round(BASELINE - value * scale, 1)
        height = round(value * scale, 1)
        cx = x + BAR_W // 2
        if focal:
            fill, stroke, label_fill, cat_fill, weight = (
                "rgba(191,69,32,0.12)",
                "#bf4520",
                "#bf4520",
                "#bf4520",
                600,
            )
        else:
            fill, stroke, label_fill, cat_fill, weight = (
                "rgba(79,93,117,0.15)",
                MUTED,
                MUTED,
                INK,
                None,
            )
        parts.append(f'<rect x="{x}" y="{top}" width="{BAR_W}" height="{height}" fill="{PAPER}"/>')
        parts.append(
            f'<rect x="{x}" y="{top}" width="{BAR_W}" height="{height}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            text(cx, round(top - 8, 1), f"{value:.4f}", size=8, family="mono", fill=label_fill, weight=weight)
        )
        parts.append(
            text(cx, 512, category, size=11, fill=cat_fill, weight=600)
        )
    parts.append(
        text(
            40,
            548,
            "TinyStories held-out slice, 276,632 tokens; focal bar is 100%, one pass.",
            size=8,
            family="mono",
            anchor="start",
            fill=MUTED,
        )
    )
    body = "\n".join(parts)
    return svg_page(
        SLUG,
        "Bar / Chapter 21",
        "Data size and duplication",
        "Bigram bits per byte on the held-out TinyStories slice by training-data fraction "
        "and repeat: the score improves from 1.8038 at 10% to 1.4783 at 100% once, then "
        "worsens to 1.5011 and 1.5252 when the full set is repeated twice and four times.",
        body,
    )
