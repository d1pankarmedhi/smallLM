from scripts.diagram_kit import ACCENT, INK, MUTED, node, svg_page, text, zone

SLUG = "ch13-vocab-paper"


def _merge(x, y, name, sub, tag):
    return node(x, y, 180, 64, name, sub, tag, "backend")


def build():
    merges = "\n".join(
        [
            _merge(60, 196, "r . -> r.", "merge 1 of 4", "M1"),
            _merge(260, 196, "l o -> lo", "merge 2 of 4", "M2"),
            _merge(60, 280, "lo w -> low", "merge 3 of 4", "M3"),
            _merge(260, 280, "e r . -> er.", "merge 4 of 4", "M4"),
        ]
    )
    rows = [
        ("PARAMS", "14,564,945", "3,754,240", INK),
        ("VAL BPB", "0.8665", "0.8636", ACCENT),
        ("TOKENS/S", "35,963", "55,136", INK),
        ("WALL TIME", "556 s", "363 s", INK),
        ("BYTES/TOKEN", "4.0701", "4.113", INK),
    ]
    table = []
    for idx, (metric, base, small, color) in enumerate(rows):
        y = 168 + idx * 28
        table.append(text(672, y, metric, size=9, family="mono", fill=MUTED, anchor="end"))
        table.append(text(744, y, base, size=10, family="mono", fill=INK))
        table.append(text(848, y, small, size=10, family="mono", fill=color))
    body = "\n".join(
        [
            zone(40, 88, 420, 384, "SENNRICH FIG. 1: BPE MERGES"),
            text(64, 132, "DICT: LOW, LOWEST, NEWER, WIDER (ONE EACH)", size=8, family="mono", fill=MUTED, anchor="start"),
            text(64, 154, "DOT = END-OF-WORD BOUNDARY", size=8, family="mono", fill=MUTED, anchor="start"),
            merges,
            text(250, 400, "AT TEST TIME: SPLIT WORD INTO CHARS, APPLY MERGES IN ORDER", size=9, family="mono", fill=INK),
            text(250, 426, "256 RAW BYTES -> 8,192 ENTRIES (CH13 TOKENIZER)", size=8, family="mono", fill=MUTED),
            zone(500, 88, 420, 384, "VOCAB TRADE: 50,257 -> 8,192"),
            text(672, 132, "VOCAB", size=9, family="mono", fill=MUTED, anchor="end"),
            text(744, 132, "50,257", size=11, weight=600, fill=INK),
            text(848, 132, "8,192", size=11, weight=600, fill=ACCENT),
            *table,
            f'<line x1="524" y1="324" x2="896" y2="324" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>',
            text(524, 352, "EMBEDDING + HEAD: 12,916,049 -> 2,105,344 PARAMS", size=9, family="mono", fill=INK, anchor="start"),
            text(524, 378, "THE 8,192 VOCAB IS 3.9x SMALLER AT 0.8636 BPB", size=9, family="mono", fill=INK, anchor="start"),
            text(524, 404, "UNIFORM BPB 3.837 -> 3.1607 (SMALLER ALPHABET)", size=8, family="mono", fill=MUTED, anchor="start"),
            text(524, 428, "FIXED 20M TOKENS / 2,441 STEPS / BATCH 16", size=8, family="mono", fill=MUTED, anchor="start"),
            text(524, 452, "SAME 8 BLOCKS, WIDTH 128, CONTEXT 512", size=8, family="mono", fill=MUTED, anchor="start"),
            text(480, 502, "ADAPTED FROM FIGURE 1 OF SENNRICH ET AL. (2016) / 4 LEARNED MERGES SHOWN", size=8, family="mono", fill=MUTED),
            text(480, 528, "PARAMS 14,564,945 -> 3,754,240 / BPB 0.8636 / 55,136 VS 35,963 TOKENS/S", size=9, family="mono", fill=INK),
        ]
    )
    return svg_page(
        SLUG,
        "Paper mechanism - Chapter 13",
        "BPE merges and the 8,192 vocabulary",
        "The four BPE merge operations learned from a toy word dictionary in the "
        "Sennrich et al. paper, next to the chapter 13 vocabulary trade: 14.56 to "
        "3.75 million parameters, 0.8665 to 0.8636 BPB, and 35,963 to 55,136 tokens "
        "per second.",
        body,
    )
