from scripts.diagram_kit import INK, MUTED, SOFT, arrow, legend, node, svg_page, text, zone

SLUG = "ch06-norm-paper"


def build():
    left_nodes = "\n".join(
        [
            node(56, 200, 112, 72, "Input x", "(B, T, 128)", tag="IN", kind="input"),
            node(200, 200, 112, 72, "Mean + var", "x - mean, / sd", tag="LN", kind="backend"),
            node(344, 200, 112, 72, "Weight + bias", "w, b: 256 params", tag="LN", kind="backend"),
        ]
    )
    right_nodes = "\n".join(
        [
            node(508, 200, 112, 72, "Input x", "(B, T, 128)", tag="IN", kind="input"),
            node(652, 200, 112, 72, "Mean square", "mean(x^2) + eps", tag="RMS", kind="focal"),
            node(796, 200, 112, 72, "Weight only", "w: 128 params", tag="RMS", kind="backend"),
        ]
    )
    arrows = [
        arrow([(168, 236), (200, 236)]),
        arrow([(312, 236), (344, 236)]),
        arrow([(620, 236), (652, 236)]),
        arrow([(764, 236), (796, 236)]),
    ]
    body = "\n".join(
        [
            text(44, 84, "METHOD: BA ET AL. (2016); ZHANG AND SENNRICH (2019)",
                 size=8, family="mono", fill=SOFT, anchor="start"),
            zone(40, 100, 428, 340, "LAYERNORM (CHAPTER 04 BASELINE)"),
            zone(492, 100, 428, 340, "RMSNORM (CHAPTER 06)"),
            *arrows,
            left_nodes,
            right_nodes,
            text(254, 324, "y = (x - mean(x)) / sqrt(var(x) + eps) * w + b",
                 size=9, family="mono", fill=INK),
            text(706, 324, "y = x / sqrt(mean(x^2) + eps) * w",
                 size=9, family="mono", fill=INK),
            text(254, 356, "CENTER + SCALE + SHIFT",
                 size=8, family="mono", fill=MUTED),
            text(706, 356, "RESCALE ONLY",
                 size=8, family="mono", fill=MUTED),
            text(254, 388, "17 NORMS x 256 PARAMS",
                 size=8, family="mono", fill=MUTED),
            text(706, 388, "17 NORMS x 128 PARAMS",
                 size=8, family="mono", fill=MUTED),
            text(480, 468,
                 "CHAPTER 06: 2,176 BIAS PARAMS REMOVED, 14,562,769 PARAMS, BPB 0.8681",
                 size=9, family="mono", fill=MUTED),
            legend(
                [
                    ("input", "Input tensor"),
                    ("backend", "Norm step"),
                    ("focal", "Simplified step"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Mechanism - Chapter 06",
        "LayerNorm vs RMSNorm on a 128-wide vector",
        "LayerNorm centers and rescales a 128-wide vector with a learned "
        "weight and bias, while RMSNorm keeps only the root-mean-square "
        "rescale and weight, removing 2,176 bias parameters across 17 norms "
        "at 0.8681 BPB.",
        body,
    )
