from scripts.diagram_kit import (
    ACCENT, ACCENT_TINT, INK, MUTED, PAPER, arrow, legend, svg_page, text,
)

SLUG = "ch15-modern"
STACK_X = 96
STACK_Y = 132
STACK_W = 800
ROW_H = 56
ROWS = [
    ("01", "Tying", "input embedding = output lm_head weight", False),
    ("02", "RMSNorm", "ln1, ln2 and ln_f: no mean, no bias", False),
    ("03", "RoPE", "rotates q and k, cos/sin buffers", False),
    ("04", "GQA", "2 KV heads for 8 query heads", True),
    ("05", "SDPA", "fused causal attention, is_causal", False),
    ("06", "SwiGLU", "down(silu(gate(x)) * up(x)), no bias", False),
]


def build():
    stack_h = ROW_H * len(ROWS)
    parts = [arrow([(68, 176), (68, 176 + stack_h - 68)])]
    parts.append(
        f'<rect x="{STACK_X}" y="{STACK_Y}" width="{STACK_W}" height="{stack_h}" rx="6" '
        f'fill="{PAPER}" stroke="{MUTED}" stroke-width="1"/>'
    )
    for i in range(1, len(ROWS)):
        y = STACK_Y + i * ROW_H
        parts.append(
            f'<line x1="{STACK_X}" y1="{y}" x2="{STACK_X + STACK_W}" y2="{y}" '
            'stroke="rgba(45,49,66,0.12)" stroke-width="0.8"/>'
        )
    focal_i = next(i for i, row in enumerate(ROWS) if row[3])
    focal_y = STACK_Y + focal_i * ROW_H
    parts.append(
        f'<rect x="{STACK_X}" y="{focal_y}" width="{STACK_W}" height="{ROW_H}" '
        f'fill="{ACCENT_TINT}" stroke="{ACCENT}" stroke-width="1.2"/>'
    )
    parts.append(
        text(STACK_X, 116, "ONE BLOCK, EIGHT TIMES, IN FORWARD ORDER", size=8, family="mono", fill=MUTED, anchor="start", ls="0.14em")
    )
    parts.append(
        text(68, 156, "FORWARD", size=8, family="mono", fill=MUTED, ls="0.14em")
    )
    for i, (index, name, note, focal) in enumerate(ROWS):
        row_y = STACK_Y + i * ROW_H
        cy = row_y + ROW_H // 2
        parts.append(
            text(STACK_X + 16, cy + 3, index, size=8, family="mono", fill=ACCENT if focal else MUTED, anchor="start", ls="0.14em")
        )
        parts.append(
            text(STACK_X + 72, cy + 5, name, size=14, weight=600, fill=INK, anchor="start")
        )
        parts.append(
            text(STACK_X + STACK_W - 16, cy + 3, note, size=9, family="mono", fill=MUTED, anchor="end")
        )
    parts.append(
        text(
            STACK_X,
            496,
            "PARAMS 7,820,544 / BPB 0.7926 / 328 s / 60,997 TOKENS/S",
            size=9,
            family="mono",
            fill=MUTED,
            anchor="start",
        )
    )
    parts.append(legend([("external", "Stack layer"), ("focal", "Focal layer")]))
    return svg_page(
        SLUG,
        "Layer stack - Chapter 15",
        "The modern tiny stack",
        "Layer stack of the six changes in the chapter 15 model, in forward "
        "order: tying, RMSNorm, RoPE, the focal GQA layer, SDPA and SwiGLU, "
        "with the measured parameter count and score.",
        "\n".join(parts),
    )
