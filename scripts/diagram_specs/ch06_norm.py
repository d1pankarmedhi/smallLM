from scripts.diagram_kit import arrow, legend, node, svg_page, zone

SLUG = "ch06_norm"


def _row(specs, y=252, h=72):
    xs = [60, 280, 500, 720]
    parts = []
    boxes = []
    for spec, x in zip(specs, xs):
        parts.append(node(x, y, 180, h, **spec))
        boxes.append((x, 180, x + 90))
    return "\n".join(parts), boxes


def build():
    specs = [
        {"name": "Input x", "sub": "activations", "kind": "input", "tag": "IN"},
        {"name": "Mean of squares", "sub": "mean(x^2)", "kind": "focal", "tag": "RMS"},
        {"name": "rsqrt + eps", "sub": "1/sqrt(ms + eps)", "kind": "backend", "tag": "RSQRT"},
        {"name": "Scale by g", "sub": "no mean, no bias", "kind": "backend", "tag": "GAIN"},
    ]
    nodes_svg, boxes = _row(specs)
    y = 288
    arrows = []
    for i in range(3):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "RMSNORM: 14,562,769 PARAMS / BPB 0.8681"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Norm step"),
                    ("focal", "The part under test"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 06",
        "RMSNorm",
        "The chapter 06 RMSNorm flow: an input vector is squared and averaged, "
        "passed through rsqrt plus eps, and scaled by a learned per-dimension "
        "gain with no mean subtraction and no bias, giving 14,562,769 "
        "parameters and 0.8681 BPB.",
        body,
    )
