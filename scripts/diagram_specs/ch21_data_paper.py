from scripts.diagram_kit import ACCENT, FONT_MONO, MUTED, legend, svg_page, text

SLUG = "ch21-data-paper"

EPOCHS = ["0.10", "0.25", "0.50", "1.00", "2.00", "4.00"]
BIGRAM = [1.8038, 1.6449, 1.5452, 1.4783, 1.5011, 1.5252]
UNIGRAM = [2.3148, 2.1987, 2.1461, 2.1180, 2.1053, 2.0996]

PLOT_LEFT = 96
PLOT_RIGHT = 888
PLOT_TOP = 88
BASELINE = 440
AXIS_MAX = 2.5
X0 = 120
PITCH = 144


def y_of(value):
    return round(BASELINE - value / AXIS_MAX * (BASELINE - PLOT_TOP), 1)


def build():
    parts = []
    # Repeated-data shade: the last two points repeat the same 500,000 tokens.
    parts.append(
        f'<rect x="624" y="88" width="264" height="352" fill="rgba(45,49,66,0.03)"/>'
    )
    parts.append(
        '<line x1="624" y1="88" x2="624" y2="440" stroke="rgba(45,49,66,0.18)" '
        'stroke-width="0.8" stroke-dasharray="4,3"/>'
    )
    parts.append(
        text(756, 108, "REPEAT COPIES", size=8, family="mono", fill=MUTED, ls="0.10em")
    )

    # Rotated value-axis caption and gridlines at 0.5 BPB steps.
    parts.append(
        f'<text transform="rotate(-90 48 264)" x="48" y="264" fill="{MUTED}" font-size="7" '
        f'font-family="{FONT_MONO}" text-anchor="middle" letter-spacing="0.14em">BITS PER BYTE</text>'
    )
    for tick in (0.5, 1.0, 1.5, 2.0, 2.5):
        ty = y_of(tick)
        parts.append(
            f'<line x1="{PLOT_LEFT}" y1="{ty}" x2="{PLOT_RIGHT}" y2="{ty}" '
            f'stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
        )
        parts.append(text(84, ty + 4, f"{tick:.1f}", size=8, family="mono", anchor="end", fill=MUTED))
    parts.append(text(84, BASELINE + 4, "0", size=8, family="mono", anchor="end", fill=MUTED))

    # Axes.
    parts.append(
        f'<line x1="{PLOT_LEFT}" y1="{PLOT_TOP}" x2="{PLOT_LEFT}" y2="{BASELINE}" '
        f'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{PLOT_LEFT}" y1="{BASELINE}" x2="{PLOT_RIGHT}" y2="{BASELINE}" '
        f'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )

    # X tick labels and axis caption.
    xs = [X0 + i * PITCH for i in range(6)]
    for x, label in zip(xs, EPOCHS):
        parts.append(text(x, 460, label, size=8, family="mono", fill=MUTED))
    parts.append(
        text(480, 484, "EFFECTIVE EPOCHS", size=8, family="mono", fill=MUTED, ls="0.14em")
    )

    # Non-focal series: unigram, muted line, no vertex dots.
    upoints = " ".join(f"{x},{y_of(v)}" for x, v in zip(xs, UNIGRAM))
    parts.append(
        f'<polyline points="{upoints}" fill="none" stroke="{MUTED}" stroke-width="1.2" '
        f'stroke-linejoin="round"/>'
    )
    for x, v in zip(xs, UNIGRAM):
        parts.append(text(x, round(y_of(v) - 10, 1), f"{v:.4f}", size=8, family="mono", fill=MUTED))

    # Focal series: bigram, accent line with vertex dots.
    bpoints = " ".join(f"{x},{y_of(v)}" for x, v in zip(xs, BIGRAM))
    parts.append(
        f'<polyline points="{bpoints}" fill="none" stroke="{ACCENT}" stroke-width="1.8" '
        f'stroke-linejoin="round"/>'
    )
    for x, v in zip(xs, BIGRAM):
        parts.append(f'<circle cx="{x}" cy="{y_of(v)}" r="4" fill="{ACCENT}"/>')
        parts.append(text(x, round(y_of(v) - 10, 1), f"{v:.4f}", size=8, family="mono", fill=ACCENT))

    # Source note and series legend.
    parts.append(
        text(
            40,
            506,
            "Held-out 50,000 tokens; counting models on the same slice. Method: Muennighoff et al. (2023).",
            size=8,
            family="mono",
            anchor="start",
            fill=MUTED,
        )
    )
    parts.append(legend([("line-accent", "Bigram BPB (focal)"), ("line-muted", "Unigram BPB")]))
    body = "\n".join(parts)
    return svg_page(
        SLUG,
        "Line / Chapter 21",
        "BPB against effective epochs, unique text vs repeated copies",
        "Bigram and unigram bits per byte over increasing amounts of unique TinyStories text and "
        "over 2x and 4x copies of the same 500,000 tokens: unique data lowers both curves, while "
        "duplication makes the bigram worse (1.4783 to 1.5011 and 1.5252) and barely moves the "
        "unigram.",
        body,
    )
