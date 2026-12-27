from scripts.diagram_kit import arrow, label_h, legend, node, svg_page, text

SLUG = "llm-reference"


def build():
    nodes_svg = "\n".join(
        [
            node(40, 248, 140, 72, "Text", sub="prompt or corpus", tag="TXT", kind="input"),
            node(212, 248, 140, 72, "Tokenizer", sub="BPE, 50,257 ids", tag="TOK", kind="backend"),
            node(384, 248, 140, 72, "Token IDs", sub="512-token window", tag="IDS", kind="backend"),
            node(556, 248, 160, 72, "Transformer", sub="attention + MLP, x8", tag="MODEL", kind="focal"),
            node(748, 248, 172, 72, "Next-token logits", sub="50,257 scores", tag="SCORES", kind="backend"),
            node(748, 104, 172, 72, "Loss + backward", sub="cross entropy, AdamW", tag="TRAIN", kind="backend"),
            node(748, 392, 172, 72, "Sample token", sub="temperature, top-k", tag="GEN", kind="focal"),
        ]
    )
    arrows = [
        arrow([(180, 284), (212, 284)]),
        arrow([(352, 284), (384, 284)]),
        arrow([(524, 284), (556, 284)]),
        arrow([(716, 284), (748, 284)]),
        arrow([(834, 248), (834, 176)]),
        arrow([(748, 140), (636, 140), (636, 248)]),
        arrow([(834, 320), (834, 392)]),
        arrow([(748, 428), (454, 428), (454, 320)]),
    ]
    labels = [
        label_h(692, 140, "UPDATE WEIGHTS"),
        label_h(600, 428, "APPEND TOKEN"),
    ]
    note = text(
        44,
        500,
        "BASELINE (CH 04): 50,257-TOKEN VOCAB / 512 CONTEXT / 8 BLOCKS / 14,564,945 PARAMS",
        size=9,
        family="mono",
        fill="#4f5d75",
        anchor="start",
    )
    body = "\n".join(
        [
            *arrows,
            *labels,
            nodes_svg,
            note,
            legend(
                [
                    ("input", "Text input"),
                    ("backend", "Processing step"),
                    ("focal", "Model or sampled token"),
                ]
            ),
        ]
    )
    return svg_page(
        SLUG,
        "Reference - How an LLM works",
        "The LLM reference",
        "How a large language model turns text into token ids, passes them through "
        "a transformer to next-token logits, and learns or writes from those logits: "
        "training compares the logits with the true next token and updates the "
        "weights; generation samples a token and appends it to the context.",
        body,
    )
