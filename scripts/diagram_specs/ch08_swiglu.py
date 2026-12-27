from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch08_swiglu"


def build():
    specs = [
        {"name": "Input x", "sub": "d=128", "kind": "input", "tag": "IN"},
        {"name": "Gate + up proj", "sub": "silu(gate), up", "kind": "backend", "tag": "PROJ"},
        {"name": "Elementwise mul", "sub": "silu(gate) * up", "kind": "focal", "tag": "MUL"},
        {"name": "Down proj", "sub": "h=344 -> 128", "kind": "backend", "tag": "DOWN"},
        {"name": "Output", "sub": "next-token scores", "kind": "store", "tag": "OUT"},
    ]
    nodes_svg, boxes = linear_row(specs, y=252, h=72)
    y = 288
    arrows = []
    for i in range(4):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i + 1][0]
        arrows.append(arrow([(x1, y), (x2, y)]))
    body = "\n".join(
        [
            zone(28, 196, 904, 168, "SWIGLU: 14,568,017 PARAMS / BPB 0.8379"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Model layer"),
                    ("focal", "The part under test"),
                    ("store", "Model output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture - Chapter 08",
        "SwiGLU",
        "The chapter 08 SwiGLU block: the input is projected by a gate branch "
        "passed through SiLU and by an up branch, multiplied elementwise, and "
        "projected down to the output, scoring 0.8379 BPB with 14,568,017 "
        "parameters.",
        body,
    )
