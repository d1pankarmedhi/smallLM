from scripts.diagram_kit import (
    ACCENT, ACCENT_TINT, INK, MUTED, PAPER, SOFT, legend, svg_page, text, zone,
)

SLUG = "ch10-alibi-paper"

ZONE_W = 420
ZONE_H = 340
ZONE_Y = 96
CELL_W = 44
CELL_H = 36
CELL_GAP = 4
GRID_Y = 148


def _cell(x, y, label, fill, stroke, label_fill, dashed=False):
    dash = ' stroke-dasharray="3,3"' if dashed else ""
    return (
        f'<rect x="{x}" y="{y}" width="{CELL_W}" height="{CELL_H}" rx="2" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="0.8"{dash}/>\n'
        + text(x + CELL_W // 2, y + 22, label, size=9, family="mono", fill=label_fill)
    )


def _triangle(zone_x, label, slopes):
    grid_x = zone_x + (ZONE_W - (6 * CELL_W + 5 * CELL_GAP)) // 2
    parts = [
        zone(zone_x, ZONE_Y, ZONE_W, ZONE_H, label),
        text(
            zone_x + ZONE_W // 2,
            132,
            "ROWS: QUERY i / COLS: KEY j 0..5",
            size=8,
            family="mono",
            fill=MUTED,
        ),
    ]
    for i in range(6):
        for j in range(6):
            x = grid_x + j * (CELL_W + CELL_GAP)
            y = GRID_Y + i * (CELL_H + CELL_GAP)
            if j > i:
                parts.append(
                    _cell(
                        x,
                        y,
                        "x",
                        PAPER,
                        "rgba(45,49,66,0.12)",
                        SOFT,
                        dashed=True,
                    )
                )
                continue
            d = i - j
            if d == 0:
                value = "0"
            elif slopes == 0.5:
                value = f"{-d * slopes:.1f}"
            else:
                value = f"{-d * slopes:.4f}"
            focal = d == 5
            parts.append(
                _cell(
                    x,
                    y,
                    value,
                    ACCENT_TINT if focal else "rgba(45,49,66,0.05)",
                    ACCENT if focal else "rgba(45,49,66,0.25)",
                    ACCENT if focal else INK,
                )
            )
    return "\n".join(parts)


def build():
    body = "\n".join(
        [
            text(
                480,
                66,
                "MEASURED ROW INVALID (MASK BUG): NO BPB NUMBER PENDING RERUN",
                size=9,
                family="mono",
                fill=MUTED,
            ),
            _triangle(40, "HEAD 0  SLOPE 0.5", 0.5),
            _triangle(500, "HEAD 7  SLOPE 0.00390625", 0.00390625),
            text(
                480,
                470,
                "DISTANCE 5 (i=5, j=0): HEAD 0 ADDS -2.50, HEAD 7 ADDS -0.0195",
                size=9,
                family="mono",
                fill=INK,
            ),
            text(
                480,
                494,
                "SLOPES 2^-1 TO 2^-8 FOR 8 HEADS / BIAS DEPENDS ONLY ON i - j",
                size=8,
                family="mono",
                fill=MUTED,
            ),
            text(
                480,
                518,
                "ADAPTED FROM FIGURE 3 OF PRESS ET AL. (2022)",
                size=8,
                family="mono",
                fill=MUTED,
            ),
            legend(
                [
                    ("store", "Causal bias cell"),
                    ("focal", "Distance 5 cell"),
                    ("optional", "Future masked"),
                ],
                y=540,
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Paper mechanism - Chapter 10",
        "ALiBi bias: head 0 local, head 7 far",
        "Lower-triangular ALiBi score biases for head 0 (slope 0.5) and head 7 "
        "(slope 0.00390625), where each penalty depends only on query-key distance "
        "i - j.",
        body,
    )
