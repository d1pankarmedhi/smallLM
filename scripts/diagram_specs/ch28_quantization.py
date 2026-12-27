from scripts.diagram_kit import arrow, legend, linear_row, svg_page, zone

SLUG = "ch28-quantization"


def build():
    specs = [
        {"name": "fp32 weights", "sub": "one output row", "kind": "input", "tag": "FP32"},
        {"name": "Absmax scale", "sub": "per-row, float32", "kind": "backend", "tag": "SCALE"},
        {"name": "int8 codes", "sub": "qmax 127 or 7", "kind": "focal", "tag": "STORE"},
        {"name": "Dequantize", "sub": "code x scale, on fly", "kind": "backend", "tag": "DEQ"},
        {"name": "Matmul", "sub": "x @ dequantized W", "kind": "store", "tag": "GEMM"},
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
            zone(28, 196, 904, 168, "WEIGHT-ONLY, INT8 OR INT4"),
            *arrows,
            nodes_svg,
            legend(
                [
                    ("input", "Input"),
                    ("backend", "Pipeline step"),
                    ("focal", "Focal step"),
                    ("store", "Output"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Architecture / Chapter 28",
        "Weight-only quantization",
        "Each fp32 weight row is divided by its absmax scale into int8 or int4 "
        "codes and dequantized on the fly for the matmul; both int8 and int4 "
        "quantization are supported.",
        body,
    )
