from scripts.diagram_kit import (
    ACCENT, ACCENT_TINT, INK, MUTED, PAPER, SOFT, legend, node, orth, svg_page,
    text, zone,
)

SLUG = "ch11-gqa-paper"

CHIP_W = 28
CHIP_H = 20
Q_Y = 156
KV_Y = 232
BUS_Y = 204
PANEL_W = 280
PANEL_Y = 92
PANEL_H = 348


def _wire(points):
    return (
        f'<path d="{orth(points)}" fill="none" stroke="{SOFT}" '
        'stroke-width="1"/>'
    )


def _chip(x, y, label, kind):
    if kind == "focal":
        return node(x, y, CHIP_W, CHIP_H, label, kind=kind, name_size=8)
    if kind == "input":
        return (
            f'<rect x="{x}" y="{y}" width="{CHIP_W}" height="{CHIP_H}" rx="4" '
            f'fill="{PAPER}"/>'
            f'<rect x="{x}" y="{y}" width="{CHIP_W}" height="{CHIP_H}" rx="4" '
            f'fill="rgba(79,93,117,0.10)" stroke="{SOFT}" stroke-width="1"/>'
            + text(x + CHIP_W // 2, y + 14, label, size=8, weight=600, fill=INK)
        )
    return node(x, y, CHIP_W, CHIP_H, label, kind=kind, name_size=8)


def _panel(zone_x, label, kv_label, kv_centers, kv_kind, cache, formula, proj):
    parts = [zone(zone_x, PANEL_Y, PANEL_W, PANEL_H, label)]
    q_centers = [zone_x + 28 + i * 32 for i in range(8)]
    for i, cx in enumerate(q_centers):
        parts.append(_chip(cx - CHIP_W // 2, Q_Y, "Q", "input"))
    wires = []
    if len(kv_centers) == 8:
        for cx in q_centers:
            wires.append(_wire([(cx, Q_Y + CHIP_H), (cx, KV_Y)]))
    elif len(kv_centers) == 1:
        for cx in q_centers:
            wires.append(_wire([(cx, Q_Y + CHIP_H), (cx, BUS_Y)]))
        wires.append(_wire([(q_centers[0], BUS_Y), (q_centers[-1], BUS_Y)]))
        mid = (q_centers[0] + q_centers[-1]) // 2
        wires.append(_wire([(mid, BUS_Y), (mid, KV_Y)]))
    else:
        for group in range(2):
            lo = group * 4
            centers = q_centers[lo:lo + 4]
            for cx in centers:
                wires.append(_wire([(cx, Q_Y + CHIP_H), (cx, BUS_Y)]))
            wires.append(_wire([(centers[0], BUS_Y), (centers[-1], BUS_Y)]))
            wires.append(
                _wire(
                    [
                        ((centers[0] + centers[-1]) // 2, BUS_Y),
                        ((centers[0] + centers[-1]) // 2, KV_Y),
                    ]
                )
            )
    kind_for_kv = "focal" if kv_kind == "focal" else kv_kind
    parts = [parts[0], *wires, *parts[1:]]
    for center in kv_centers:
        parts.append(_chip(zone_x + center - CHIP_W // 2, KV_Y, "KV", kind_for_kv))
    mid = zone_x + PANEL_W // 2
    parts.extend(
        [
            text(mid, 306, f"KV HEADS: {kv_label}", size=8, family="mono", fill=MUTED),
            text(mid, 340, cache, size=14, weight=600, fill=INK),
            text(mid, 362, "NUMBERS PER TOKEN PER LAYER", size=8, family="mono", fill=MUTED),
            text(mid, 392, formula, size=9, family="mono", fill=INK),
            text(mid, 418, proj, size=8, family="mono", fill=MUTED),
        ]
    )
    return "\n".join(parts)


def build():
    body = "\n".join(
        [
            _panel(40, "MHA: 8 KV HEADS", "8", [28 + i * 32 for i in range(8)], "backend", "CACHE 256", "8 x 16 x 2 = 256", "k_proj, v_proj: 128 -> 128"),
            _panel(340, "MQA: 1 KV HEAD", "1", [140], "backend", "CACHE 32", "1 x 16 x 2 = 32", "n_kv_head = 1"),
            _panel(640, "GQA: 2 KV HEADS", "2", [76, 204], "focal", "CACHE 64", "2 x 16 x 2 = 64", "k_proj, v_proj: 128 -> 32"),
            text(
                480,
                474,
                "GQA CUTS THE CACHE 4x: 256 -> 64 NUMBERS PER TOKEN PER LAYER",
                size=9,
                family="mono",
                fill=MUTED,
            ),
            text(
                480,
                498,
                "PARAMS 14,368,337 (196,608 FEWER) / VAL BPB 0.8826 VS 0.8665",
                size=9,
                family="mono",
                fill=INK,
            ),
            text(
                480,
                522,
                "ADAPTED FROM FIGURE 2 OF AINSLIE ET AL. (2023) / NO CACHE IN CH11: THESE ARE ARITHMETIC",
                size=8,
                family="mono",
                fill=MUTED,
            ),
            legend(
                [
                    ("input", "Q head"),
                    ("backend", "KV head"),
                    ("focal", "GQA shared KV"),
                ],
                y=546,
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Paper mechanism - Chapter 11",
        "GQA: 8 query heads, 2 shared KV heads",
        "Comparison of multi-head, multi-query and grouped-query attention at eight "
        "query heads, showing eight, one or two key-value heads and 256, 32 or 64 "
        "cached numbers per token per layer.",
        body,
    )
