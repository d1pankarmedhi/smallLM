from scripts.diagram_kit import (
    MUTED, SOFT, arrow, label_v, legend, node, svg_page, text, zone,
)

SLUG = "ch18-precision-paper"


def build():
    nodes_svg = "\n".join(
        [
            node(44, 152, 152, 72, "Batch", sub="(16, 512)", tag="IN", kind="input"),
            node(224, 152, 152, 72, "Fused c_attn", sub="128 -> 384", tag="QKV", kind="focal"),
            node(404, 152, 152, 72, "Split q, k, v", sub="3 x 128 wide", tag="SPLIT", kind="backend"),
            node(584, 152, 152, 72, "8 blocks", sub="same math as ch04", tag="BLOCKS", kind="backend"),
            node(764, 152, 152, 72, "Logits + loss", sub="BPB 0.8659", tag="OUT", kind="store"),
            node(764, 352, 152, 72, "Loss scale", sub="GradScaler fp16", tag="SCALE", kind="store"),
            node(584, 352, 152, 72, "Recompute block", sub="checkpoint on", tag="RECOMP", kind="focal"),
            node(404, 352, 152, 72, "Unscale + clip", sub="clip norm 1.0", tag="GRAD", kind="backend"),
            node(224, 352, 152, 72, "Fused AdamW", sub="fp32 master weights", tag="OPTIM", kind="store"),
        ]
    )
    arrows = [
        arrow([(196, 188), (224, 188)]),
        arrow([(376, 188), (404, 188)]),
        arrow([(556, 188), (584, 188)]),
        arrow([(736, 188), (764, 188)]),
        arrow([(840, 224), (840, 352)]),
        arrow([(764, 388), (736, 388)]),
        arrow([(584, 388), (556, 388)]),
        arrow([(404, 388), (376, 388)]),
        arrow([(660, 224), (660, 352)], dashed=True),
    ]
    labels = [
        label_v(840, 288, "SCALE", side="right"),
        label_v(660, 288, "RECOMPUTE", side="right"),
    ]
    body = "\n".join(
        [
            text(
                40,
                88,
                "FP16 + FP32 MASTER: FIG. 1 OF MICIKEVICIUS ET AL. (2018); RECOMPUTE: CHEN ET AL. (2016); COMPILE: ANSEL ET AL. (2024)",
                size=8,
                family="mono",
                fill=SOFT,
                anchor="start",
                ls="0.08em",
            ),
            zone(40, 104, 880, 168, "FORWARD: FP16 AUTOCAST, FUSED QKV"),
            zone(40, 304, 880, 168, "BACKWARD: RECOMPUTE, CLIP, FUSED ADAMW"),
            *arrows,
            *labels,
            nodes_svg,
            text(
                64,
                452,
                "VAL BPB 0.8659 (CH04: 0.8665) / 544.5 s / 36,726.5 TOKENS/S / PEAK 6,956.6 MB",
                size=9,
                family="mono",
                fill=MUTED,
                anchor="start",
            ),
            legend(
                [
                    ("input", "Batch input"),
                    ("backend", "Same-math op"),
                    ("focal", "Speed change"),
                    ("store", "State and result"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Method - Chapter 18",
        "Fused qkv and mixed precision under the hood",
        "Forward: one fused 128-to-384 projection is split into q, k, and v, then eight "
        "blocks run under float16 autocast. Backward: checkpointed blocks recompute their "
        "activations, the scaled loss is unscaled and clipped, and fused AdamW updates "
        "float32 master weights; val BPB stays at 0.8659.",
        body,
    )
