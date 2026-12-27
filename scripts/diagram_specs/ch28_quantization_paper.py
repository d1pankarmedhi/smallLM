from scripts.diagram_kit import arrow, legend, node, svg_page, text, zone

SLUG = "ch28_quantization_paper"


def build():
    pipe_specs = [
        {"name": "FP32 row", "sub": "[0.5,-1,0.2,0]", "kind": "input", "tag": "ROW"},
        {"name": "Row absmax", "sub": "max |w| = 1.0", "kind": "backend", "tag": "ABSMAX"},
        {"name": "Scale s", "sub": "absmax / qmax", "kind": "backend", "tag": "SCALE"},
        {"name": "Quantize", "sub": "round(w / s), clamp", "kind": "focal", "tag": "ROUND"},
        {"name": "Dequantize", "sub": "q x s in forward", "kind": "store", "tag": "W_HAT"},
    ]
    pipe_xs = [40, 224, 408, 592, 776]
    pipe_y = 156
    pipe_h = 72
    pipe_nodes = "\n".join(
        node(x, pipe_y, 144, pipe_h, **spec) for x, spec in zip(pipe_xs, pipe_specs)
    )
    pipe_arrows = []
    for i in range(4):
        x1 = pipe_xs[i] + 144
        x2 = pipe_xs[i + 1]
        pipe_arrows.append(arrow([(x1, 192), (x2, 192)]))

    body = "\n".join(
        [
            text(
                40,
                92,
                "Only the 48 block linears (1,572,864 weights) are quantized; "
                "embeddings, LayerNorm, head and bias stay fp32.",
                size=10,
                anchor="start",
            ),
            zone(28, 112, 904, 140, "PER OUTPUT ROW: ABSMAX SCALE, ROUND, CLAMP, DEQUANTIZE"),
            zone(28, 280, 904, 184, "WORKED ROW: 8 BITS VS 4 BITS, SAME FP32 INPUT"),
            *pipe_arrows,
            pipe_nodes,
            node(
                40,
                328,
                424,
                72,
                "Int8: qmax 127",
                "q = [64, -127, 25, 0], s = 0.007874",
                tag="8-BIT",
                kind="backend",
            ),
            node(
                496,
                328,
                424,
                72,
                "Int4: qmax 7",
                "q = [3, -7, 1, 0], s = 0.142857",
                tag="4-BIT",
                kind="backend",
            ),
            text(252, 428, "w_hat = [0.5039, -1.0, 0.1969, 0.0]", size=10, family="mono"),
            text(708, 428, "w_hat = [0.4286, -1.0, 0.1429, 0.0]", size=10, family="mono"),
            text(
                480,
                450,
                "Int4 codes stay in [-7, 7] inside an int8 tensor; no 2-per-byte packing is implemented.",
                size=9,
                fill="#4f5d75",
            ),
            text(
                40,
                488,
                "Weights: fp32 58,259,780 B -> int8 53,578,052 B (-8.0%) -> "
                "int4 52,791,620 B (-9.4%); BPB not measured yet.",
                size=10,
                anchor="start",
            ),
            text(
                40,
                510,
                "METHOD: DETTMERS ET AL. (2022); FRANTAR ET AL. (2023); LIN ET AL. (2024)",
                size=8,
                family="mono",
                fill="#4f5d75",
                anchor="start",
                ls="0.06em",
            ),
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
        "Mechanism - Chapter 28",
        "Per-row absmax weight quantization",
        "One fp32 output row is scaled by its absmax divided by qmax of 127 or 7, "
        "rounded and clamped to int8 codes, then rebuilt as q times s inside "
        "forward; the worked row shows 8-bit and 4-bit codes and rebuild values, "
        "and byte accounting leaves 12,931,328 embedding and head values in fp32.",
        body,
    )
