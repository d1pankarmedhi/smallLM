from scripts.diagram_kit import (
    MUTED, arrow, label_v, legend, node, svg_page, text,
)

SLUG = "ch15_modern_paper"


def build():
    chip_w, chip_h = 176, 64
    left_x, right_x = 48, 736
    row_y = [104, 192, 280]
    left = [
        ("Tying", "chapter 05", "05"),
        ("RMSNorm", "chapter 06", "06"),
        ("RoPE", "chapter 09", "09"),
    ]
    right = [
        ("SDPA", "chapter 07", "07"),
        ("SwiGLU", "chapter 08", "08"),
        ("GQA", "chapter 11", "11"),
    ]
    nodes = []
    for y, (name, sub, tag) in zip(row_y, left):
        nodes.append(node(left_x, y, chip_w, chip_h, name=name, sub=sub, tag=tag, kind="backend"))
    for y, (name, sub, tag) in zip(row_y, right):
        nodes.append(node(right_x, y, chip_w, chip_h, name=name, sub=sub, tag=tag, kind="backend"))
    nodes.append(node(440, 244, 208, 72, name="Chapter 15 block", sub="8 blocks, 6 changes", tag="CH15", kind="focal"))
    nodes.append(node(444, 400, 200, 72, name="Ch15 result", sub="BPB 0.7926, 7,820,544", tag="OUT", kind="store"))

    cy = [y + chip_h // 2 for y in row_y]
    arrows = [
        arrow([(left_x + chip_w, cy[0]), (420, cy[0]), (420, 262), (440, 262)]),
        arrow([(left_x + chip_w, cy[1]), (408, cy[1]), (408, 280), (440, 280)]),
        arrow([(left_x + chip_w, cy[2]), (396, cy[2]), (396, 298), (440, 298)]),
        arrow([(right_x, cy[0]), (668, cy[0]), (668, 262), (648, 262)]),
        arrow([(right_x, cy[1]), (680, cy[1]), (680, 280), (648, 280)]),
        arrow([(right_x, cy[2]), (692, cy[2]), (692, 298), (648, 298)]),
        arrow([(544, 316), (544, 400)]),
    ]

    body = "\n".join(
        [
            *arrows,
            label_v(544, 358, "RESULT", side="right"),
            *nodes,
            text(48, 64, "SIX SOURCE CHANGES, NO NEW ONES", size=8, family="mono", fill=MUTED, anchor="start", ls="0.14em"),
            text(912, 64, "ONE COMBINED STACK", size=8, family="mono", fill=MUTED, anchor="end", ls="0.14em"),
            text(40, 496, "PARAMS 7,820,544 / BPB 0.7926 / 327.8 s / 60,997 TOKENS/S",
                 size=9, family="mono", fill=MUTED, anchor="start"),
            text(40, 516, "SOURCES: PRESS & WOLF 2017; ZHANG & SENNRICH 2019; DAO ET AL. 2022; SHAZEER 2020; SU ET AL. 2021; AINSLIE ET AL. 2023",
                 size=8, family="mono", fill=MUTED, anchor="start"),
            legend(
                [
                    ("backend", "Source chapter change"),
                    ("focal", "Combined block"),
                    ("store", "Measured run"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Composition - Chapter 15",
        "Six changes compose into the chapter 15 model",
        "Composition diagram for the chapter 15 model: six source changes from "
        "chapters 05 to 11 (tying, RMSNorm, RoPE, SDPA, SwiGLU, GQA) feed one "
        "combined eight-block stack that measures 7,820,544 parameters, 0.7926 "
        "BPB, 327.8 s, and 60,997 tokens per second.",
        body,
    )
