from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, text, zone

SLUG = "ch24-static-cache-paper"


def build():
    nodes_svg = "\n".join(
        [
            # Lane A: dynamic cache uses torch.cat and a new shape every step.
            node(72, 120, 240, 72, "Cache S slots", sub="shape (B,H,S,D)", tag="CH23", kind="input"),
            node(360, 120, 240, 72, "torch.cat", sub="alloc S+1, copy S", tag="EVERY STEP", kind="backend"),
            node(648, 120, 240, 72, "New cache", sub="shape (B,H,S+1,D)", tag="COPY", kind="backend"),
            # Lane B: allocate one buffer per layer and write in place at the cursor.
            node(56, 312, 144, 72, "Allocate once", sub="(B,8,512,16)", tag="ALLOC", kind="input"),
            node(232, 312, 144, 72, "Fixed buffer", sub="same shape each step", tag="BUFFER", kind="focal"),
            node(408, 312, 144, 72, "Write at pos", sub="k, v slice store", tag="CURSOR", kind="backend"),
            node(584, 312, 144, 72, "Mask past S", sub="unused = -inf", tag="MASK", kind="backend"),
            node(760, 312, 144, 72, "Attention", sub="reads full buffer", tag="OUT", kind="store"),
        ]
    )
    arrows = [
        # Lane A.
        arrow([(312, 156), (360, 156)]),
        arrow([(600, 156), (648, 156)]),
        # Lane B forward path.
        arrow([(200, 348), (232, 348)]),
        arrow([(376, 348), (408, 348)]),
        arrow([(552, 348), (584, 348)]),
        arrow([(728, 348), (760, 348)]),
        # Loop: attention feeds the next token back into the in-place write.
        arrow([(832, 384), (832, 424), (480, 424), (480, 384)], dashed=True, width=1),
    ]
    body = "\n".join(
        [
            zone(28, 88, 904, 172, "DYNAMIC CACHE: TORCH.CAT EVERY STEP"),
            zone(28, 276, 904, 220, "STATIC CACHE: ALLOCATE ONCE, WRITE IN PLACE"),
            *arrows,
            label_h(656, 424, "NEXT STEP"),
            nodes_svg,
            text(
                56,
                220,
                "Each step: torch.cat past and new, allocate (B,H,S+1,D), copy S past entries.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                56,
                240,
                "Over 512 steps: 1 + 2 + ... + 512 = 131,328 positions per layer, each for k and v; shapes change.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                56,
                452,
                "Per step: write k, v at cache_pos, mask slots past S to -inf, attend over the buffer.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                56,
                474,
                "Fixed shapes suit CUDA graph capture; 4.4249 -> 4.3152 ms/token, 225.99 -> 231.74 tokens/s.",
                size=9,
                anchor="start",
                fill="#4f5d75",
            ),
            text(
                40,
                508,
                "Method: HF Transformers cache guide; Kwon et al. (2023). CPU, 2 layers, 4 heads, 128 slots.",
                size=8,
                family="mono",
                anchor="start",
                fill="#4f5d75",
            ),
            legend(
                [
                    ("input", "Existing cache / alloc"),
                    ("backend", "Data movement"),
                    ("focal", "Fixed buffer (focal)"),
                    ("store", "Attention output"),
                    ("line-dashed", "Decode loop"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism / Chapter 24",
        "Dynamic cache growth vs a static preallocated cache",
        "Two cache layouts: chapter 23 reallocates and copies the whole history with torch.cat at "
        "every step, while chapter 24 allocates one fixed (B,8,512,16) buffer per layer, writes at a "
        "cursor, masks slots past the valid length to -inf, and reaches 231.74 tokens per second "
        "against 225.99 on the same CPU benchmark.",
        body,
    )
