from scripts.diagram_kit import ACCENT, INK, MUTED, PAPER, svg_page, text

SLUG = "ch13-vocab"
PLOT_X0 = 120
PLOT_X1 = 880
PLOT_Y_TOP = 132
PLOT_Y_BASE = 472
Y_MAX = 16.0
BAR_W = 160
BAR_XS = [220, 620]
BARS = [
    {"label": "VOCAB 50,257", "millions": 14.564945, "bpb": "0.8665", "focal": False},
    {"label": "VOCAB 8,192", "millions": 3.754240, "bpb": "0.8636", "focal": True},
]


def _y(value):
    return PLOT_Y_BASE - value / Y_MAX * (PLOT_Y_BASE - PLOT_Y_TOP)


def build():
    parts = []
    for tick in [0, 4, 8, 12, 16]:
        y = _y(tick)
        if tick != 0:
            parts.append(
                f'<line x1="{PLOT_X0}" y1="{y:g}" x2="{PLOT_X1}" y2="{y:g}" '
                'stroke="rgba(45,49,66,0.08)" stroke-width="0.8"/>'
            )
        parts.append(
            text(PLOT_X0 - 8, y + 3, str(tick), size=8, family="mono", fill=MUTED, anchor="end")
        )
    parts.append(
        f'<line x1="{PLOT_X0}" y1="{PLOT_Y_TOP}" x2="{PLOT_X0}" y2="{PLOT_Y_BASE}" '
        'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{PLOT_X0}" y1="{PLOT_Y_BASE}" x2="{PLOT_X1}" y2="{PLOT_Y_BASE}" '
        'stroke="rgba(45,49,66,0.25)" stroke-width="1"/>'
    )
    parts.append(
        text(PLOT_X0, 116, "PARAMS (M)", size=8, family="mono", fill=MUTED, anchor="start", ls="0.14em")
    )
    for x, bar in zip(BAR_XS, BARS):
        top = _y(bar["millions"])
        fill = "rgba(191,69,32,0.12)" if bar["focal"] else "rgba(79,93,117,0.15)"
        stroke = ACCENT if bar["focal"] else MUTED
        parts.append(
            f'<rect x="{x}" y="{top:.2f}" width="{BAR_W}" height="{PLOT_Y_BASE - top:.2f}" fill="{PAPER}"/>'
        )
        parts.append(
            f'<rect x="{x}" y="{top:.2f}" width="{BAR_W}" height="{PLOT_Y_BASE - top:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        )
        cx = x + BAR_W // 2
        parts.append(
            text(
                cx,
                top - 10,
                f"{bar['millions']:.2f}M PARAMS",
                size=8,
                family="mono",
                fill=ACCENT if bar["focal"] else MUTED,
            )
        )
        parts.append(text(cx, 500, bar["label"], size=11, weight=600, fill=INK))
        parts.append(
            text(cx, 524, f"BPB {bar['bpb']}", size=9, family="mono", fill=MUTED)
        )
    body = "\n".join(parts)
    return svg_page(
        SLUG,
        "Bar chart - Chapter 13",
        "A smaller vocabulary",
        "Bar chart of parameter count in millions for two vocabulary sizes: the "
        "50,257-token table at 14.56 million parameters and 0.8665 BPB, and the "
        "focal 8,192-token table at 3.75 million parameters and 0.8636 BPB.",
        body,
    )
