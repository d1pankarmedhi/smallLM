from scripts.diagram_kit import (
    ACCENT, INK, MUTED, arrow, label_h, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch14-mla-paper"


def build():
    nodes = "\n".join(
        [
            node(40, 184, 128, 72, "Hidden h", "B x T x 128", "IN", "input"),
            node(204, 124, 160, 72, "k_proj, v_proj", "2 x 128 -> 128", "CH04", "backend"),
            node(204, 264, 160, 72, "kv_down", "128 -> 64", "DOWN", "backend"),
            node(404, 124, 160, 72, "K, V per head", "256 nums / token", "CH04", "backend"),
            node(404, 264, 160, 72, "c_KV", "64 nums / token", "CACHE", "accent-store"),
            node(604, 264, 140, 72, "k_up, v_up", "64 -> 128 each", "UP", "backend"),
            node(800, 124, 120, 72, "Attention", "8 heads x 16", "OUT", "backend"),
        ]
    )
    arrows = "\n".join(
        [
            arrow([(168, 208), (188, 208), (188, 160), (204, 160)]),
            arrow([(168, 232), (188, 232), (188, 300), (204, 300)]),
            arrow([(364, 160), (404, 160)]),
            arrow([(364, 300), (404, 300)]),
            arrow([(564, 300), (604, 300)]),
            arrow([(564, 160), (800, 160)]),
            arrow([(744, 300), (816, 300), (816, 196)]),
        ]
    )
    labels = "\n".join(
        [
            label_h(384, 160, "K, V"),
            label_h(384, 300, "64"),
            label_h(584, 300, "UP"),
            label_h(682, 160, "SCORES"),
            label_v(816, 252, "K, V", side="left"),
        ]
    )
    body = "\n".join(
        [
            text(
                480,
                64,
                "LOW-RANK KV COMPRESSION: STORE c_KV ONLY, REBUILD K AND V",
                size=9,
                family="mono",
                fill=MUTED,
            ),
            zone(28, 88, 904, 396, "LATENT KV CACHE (MLA)"),
            arrows,
            labels,
            nodes,
            text(52, 376, "CACHE PER TOKEN PER LAYER", size=8, family="mono", fill=MUTED, anchor="start"),
            text(52, 404, "CH04: K AND V = 2 x 128 = 256 NUMBERS", size=9, family="mono", fill=INK, anchor="start"),
            text(52, 430, "CH14: c_KV = 64 NUMBERS (4x SMALLER)", size=10, family="mono", fill=ACCENT, anchor="start"),
            text(
                52,
                458,
                "512 TOKENS, 8 LAYERS: 262,144 NUMBERS (1 MB FP32) VS 1,048,576 (4 MB)",
                size=8,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            text(
                480,
                506,
                "ADAPTED FROM FIGURE 3 OF DEEPSEEK-AI (2024), SIMPLIFIED: NO DECOUPLED ROPE",
                size=8,
                family="mono",
                fill=MUTED,
            ),
            text(
                480,
                528,
                "PARAMS 14,499,409 / VAL BPB 0.9136 VS 0.8665 / Q = q_proj(x), NOT CACHED",
                size=9,
                family="mono",
                fill=INK,
            ),
            legend(
                [
                    ("input", "Hidden state"),
                    ("backend", "Projection or head"),
                    ("accent-store", "c_KV cache"),
                ],
                y=550,
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Paper mechanism - Chapter 14",
        "MLA: cache c_KV, rebuild K and V",
        "The 128-wide hidden state is down-projected to a 64-number latent c_KV that "
        "is cached, then up-projected into per-head keys and values, next to the "
        "chapter 04 path that caches 256 numbers per token per layer.",
        body,
    )
