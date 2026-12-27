import math

from scripts.diagram_kit import (
    ACCENT, MUTED, SOFT, arrow, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch16-schedule-paper"

TOTAL = 2441
WARMUP = 150
DECAY_START = 1952
LR_MAX = 1e-3
LR_MIN = 1e-4

X0, X1 = 512, 888
Y_TOP, Y_BOT = 160, 416


def px(step):
    return X0 + step / TOTAL * (X1 - X0)


def py(lr):
    return Y_BOT - (lr - LR_MIN) / (LR_MAX - LR_MIN) * (Y_BOT - Y_TOP)


def cosine_lr(step):
    if step < WARMUP:
        return LR_MAX * (0.1 + 0.9 * step / WARMUP)
    u = (step - WARMUP) / (TOTAL - WARMUP)
    return LR_MIN + (LR_MAX - LR_MIN) * 0.5 * (1.0 + math.cos(math.pi * u))


def polyline(points, stroke, width=1.2, dots=False):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    out = (
        f'<polyline points="{pts}" fill="none" stroke="{stroke}" '
        f'stroke-width="{width}" stroke-linejoin="round"/>'
    )
    if dots:
        for x, y in points:
            out += f'\n<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{stroke}"/>'
    return out


def build():
    # Left panel: scaled residual init.
    left_nodes = "\n".join(
        [
            node(64, 160, 152, 72, "Linear init", sub="std 0.02", tag="ALL", kind="input"),
            node(248, 160, 152, 72, "Residual out", sub="out_proj, mlp 2", tag="16 MAT", kind="backend"),
            node(248, 304, 152, 72, "Scaled out", sub="std 0.005", tag="x0.25", kind="focal"),
            node(64, 304, 152, 72, "Residual stream", sub="16 writes, 4x smaller", tag="STEP 0", kind="store"),
        ]
    )
    left_arrows = [
        arrow([(216, 196), (248, 196)]),
        arrow([(324, 232), (324, 304)]),
        arrow([(248, 340), (216, 340)]),
    ]
    left_labels = [
        label_v(324, 268, "x 0.25", side="right"),
    ]

    # Right panel: cosine vs WSD learning-rate curves.
    steps = list(range(WARMUP, TOTAL + 1, 61))
    if steps[-1] != TOTAL:
        steps.append(TOTAL)
    cosine_pts = [(px(WARMUP), py(LR_MAX))] + [(px(s), py(cosine_lr(s))) for s in steps]
    wsd_pts = [
        (px(WARMUP), py(LR_MAX)),
        (px(DECAY_START), py(LR_MAX)),
        (px(TOTAL), py(LR_MIN)),
    ]
    warm_pts = [(px(0), py(LR_MIN)), (px(WARMUP), py(LR_MAX))]

    axis = "\n".join(
        [
            f'<line x1="{X0}" y1="{Y_TOP}" x2="{X0}" y2="{Y_BOT}" stroke="rgba(45,49,66,0.30)" stroke-width="1"/>',
            f'<line x1="{X0}" y1="{Y_BOT}" x2="{X1}" y2="{Y_BOT}" stroke="rgba(45,49,66,0.30)" stroke-width="1"/>',
            f'<line x1="{px(WARMUP):.1f}" y1="{Y_TOP}" x2="{px(WARMUP):.1f}" y2="{Y_BOT}" '
            'stroke="rgba(45,49,66,0.18)" stroke-width="1" stroke-dasharray="3,3"/>',
            f'<line x1="{px(DECAY_START):.1f}" y1="{Y_TOP}" x2="{px(DECAY_START):.1f}" y2="{Y_BOT}" '
            'stroke="rgba(45,49,66,0.18)" stroke-width="1" stroke-dasharray="3,3"/>',
        ]
    )
    curves = "\n".join(
        [
            polyline(warm_pts, MUTED, 1.2),
            polyline(cosine_pts, MUTED, 1.2),
            polyline(wsd_pts, ACCENT, 1.8, dots=True),
        ]
    )
    ticks = "\n".join(
        [
            text(X0, 434, "0", size=8, family="mono", fill=MUTED),
            text(px(WARMUP), 434, "150", size=8, family="mono", fill=MUTED),
            text(px(DECAY_START), 434, "1,952", size=8, family="mono", fill=MUTED),
            text(X1, 434, "2,441", size=8, family="mono", fill=MUTED, anchor="end"),
            text(504, 164, "1e-3", size=8, family="mono", fill=MUTED, anchor="end"),
            text(504, 420, "1e-4", size=8, family="mono", fill=MUTED, anchor="end"),
            text(504, 140, "LR", size=8, family="mono", fill=SOFT, anchor="end"),
            text(700, 452, "STEP", size=8, family="mono", fill=SOFT),
            text(674, 180, "STABLE", size=8, family="mono", fill=MUTED, ls="0.06em"),
            text(850, 212, "DECAY", size=8, family="mono", fill=MUTED, ls="0.06em"),
        ]
    )

    body = "\n".join(
        [
            text(
                40,
                88,
                "METHOD: RADFORD ET AL. (2019); HU ET AL. (2024); LOSHCHILOV AND HUTTER (2017)",
                size=8,
                family="mono",
                fill=SOFT,
                anchor="start",
                ls="0.08em",
            ),
            zone(40, 104, 392, 388, "SCALED RESIDUAL INIT"),
            zone(456, 104, 464, 388, "LR SCHEDULE, 2,441 STEPS"),
            *left_arrows,
            *left_labels,
            left_nodes,
            text(64, 260, "Other weights stay at std 0.02", size=9, fill=MUTED, anchor="start"),
            text(64, 416, "resid_scale = 1 / sqrt(2 * 8) = 0.25", size=9, family="mono", fill=MUTED, anchor="start"),
            text(
                64,
                446,
                "VAL BPB 0.8465 / 14,564,945 PARAMS / 558.2 s",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            axis,
            curves,
            ticks,
            text(
                472,
                474,
                "Cosine and WSD share the 150-step warmup; both end at 1e-4.",
                size=9,
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Init input"),
                    ("backend", "Residual layer"),
                    ("focal", "Scaled out"),
                    ("store", "Step 0 state"),
                    ("line-muted", "Cosine lr"),
                    ("line-accent", "WSD lr"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Method - Chapter 16",
        "Scaled residual init and the learning-rate schedule",
        "Left: the two residual projections in each of eight blocks start at std 0.005 "
        "instead of 0.02. Right: cosine and warmup-stable-decay learning-rate curves over "
        "this chapter's 2,441 steps, both starting with a 150-step warmup to 1e-3 and "
        "ending at 1e-4.",
        body,
    )
