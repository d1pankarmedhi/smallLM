from scripts.diagram_kit import (
    ACCENT, MUTED, arrow, label_h, legend, node, svg_page, text, zone,
)

SLUG = "ch14-mla"
W = 128
H = 72
Y = 252
ARROW_Y = Y + H // 2
XS = [40, 228, 416, 604, 792]


def build():
    specs = [
        {"name": "Hidden h", "sub": "d = 128", "tag": "IN", "kind": "input"},
        {"name": "Down-proj", "sub": "W_DKV, 128 -> 64", "tag": "DOWN", "kind": "backend"},
        {"name": "Latent c", "sub": "64 per token", "tag": "CACHE", "kind": "accent-store"},
        {"name": "Up-proj", "sub": "k_up and v_up", "tag": "UP", "kind": "backend"},
        {"name": "Attention", "sub": "BPB 0.9136", "tag": "OUT", "kind": "store"},
    ]
    nodes_svg = "\n".join(node(x, Y, W, H, **spec) for x, spec in zip(XS, specs))
    arrows = []
    labels = []
    for i, caption in enumerate(["DOWN", "STORE", "UP", "K, V"]):
        x1 = XS[i] + W
        x2 = XS[i + 1]
        focal = i == 1
        arrows.append(
            arrow(
                [(x1, ARROW_Y), (x2, ARROW_Y)],
                color=ACCENT if focal else MUTED,
                marker="arrow-accent" if focal else "arrow",
            )
        )
        labels.append(
            label_h((x1 + x2) // 2, ARROW_Y, caption, color=ACCENT if focal else MUTED)
        )
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "LATENT KV PATH (MLA)"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                44,
                420,
                "PARAMS 14,499,409 / CACHE 256 -> 64 NUMBERS (4x) / BPB +0.047 VS CH04",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Residual stream"),
                    ("backend", "Projection"),
                    ("accent-store", "Compressed KV cache"),
                    ("store", "Measured output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 14",
        "MLA: a latent KV cache",
        "The 128-wide hidden state is projected down to a 64-number latent per "
        "token, stored as the cache, and up-projected back into keys and values "
        "that feed attention.",
        body,
    )
