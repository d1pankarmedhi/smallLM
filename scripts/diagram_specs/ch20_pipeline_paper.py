from scripts.diagram_kit import ACCENT, INK, MUTED, legend, svg_page, text

SLUG = "ch20-pipeline-paper"


def hbar(x, y, h, value, maximum, span, fill, stroke):
    """Horizontal bar scaled from zero; tiny values keep a 1px visible sliver."""
    width = round(value / maximum * span, 1)
    draw = max(1.0, width)
    return (
        f'<rect x="{x}" y="{y}" width="{draw:g}" height="{h}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1"/>'
    )


def build():
    parts = []
    # Panel titles and the divider between the two measures.
    parts.append(text(40, 100, "STARTUP AND MEMORY", size=8, family="mono", anchor="start", fill=MUTED, ls="0.14em"))
    parts.append(text(500, 100, "BATCHES PER SECOND", size=8, family="mono", anchor="start", fill=MUTED, ls="0.14em"))
    parts.append('<line x1="480" y1="88" x2="480" y2="472" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>')

    # Left panel: startup time and memory, old list vs Batcher.
    parts.append(text(160, 136, "STARTUP (S)", size=8, family="mono", anchor="start", fill=MUTED))
    startup = [("Old list", 10.78, "10.78 s", False), ("Batcher", 0.00, "0.00 s", True)]
    for i, (label, value, shown, focal) in enumerate(startup):
        y = 152 + i * 32
        parts.append(text(152, y + 14, label, size=10, weight=600, anchor="end", fill=INK))
        if focal:
            parts.append(hbar(160, y, 20, value, 10.78, 210, "rgba(191,69,32,0.12)", ACCENT))
            parts.append(text(176, y + 14, shown, size=8, family="mono", anchor="start", fill=ACCENT))
        else:
            parts.append(hbar(160, y, 20, value, 10.78, 210, "rgba(79,93,117,0.15)", MUTED))
            parts.append(text(160 + 210 + 8, y + 14, shown, size=8, family="mono", anchor="start", fill=MUTED))

    parts.append(text(160, 252, "MEMORY (MB)", size=8, family="mono", anchor="start", fill=MUTED))
    memory = [("Old list", 1068.2, "1068.2 MB", False), ("Batcher", 0.3, "0.3 MB", True)]
    for i, (label, value, shown, focal) in enumerate(memory):
        y = 268 + i * 32
        parts.append(text(152, y + 14, label, size=10, weight=600, anchor="end", fill=INK))
        if focal:
            parts.append(hbar(160, y, 20, value, 1068.2, 210, "rgba(191,69,32,0.12)", ACCENT))
            parts.append(text(176, y + 14, shown, size=8, family="mono", anchor="start", fill=ACCENT))
        else:
            parts.append(hbar(160, y, 20, value, 1068.2, 210, "rgba(79,93,117,0.15)", MUTED))
            parts.append(text(160 + 210 + 8, y + 14, shown, size=8, family="mono", anchor="start", fill=MUTED))

    # Right panel: throughput for Batcher and the three DataLoader worker counts.
    rows = [
        ("Batcher", 7844.1, True),
        ("Workers 0", 2506.4, False),
        ("Workers 2", 21.6, False),
        ("Workers 4", 16.1, False),
    ]
    for i, (label, value, focal) in enumerate(rows):
        y = 152 + i * 56
        parts.append(text(672, y + 14, label, size=10, weight=600, anchor="end", fill=INK))
        if focal:
            parts.append(hbar(680, y, 20, value, 7844.1, 160, "rgba(191,69,32,0.12)", ACCENT))
            width = max(1.0, round(value / 7844.1 * 160, 1))
            parts.append(text(680 + width + 8, y + 14, f"{value:.1f}", size=8, family="mono", anchor="start", fill=ACCENT))
        else:
            parts.append(hbar(680, y, 20, value, 7844.1, 160, "rgba(79,93,117,0.15)", MUTED))
            width = max(1.0, round(value / 7844.1 * 160, 1))
            parts.append(text(680 + width + 8, y + 14, f"{value:.1f}", size=8, family="mono", anchor="start", fill=MUTED))

    # Explain what the left-panel gap means: copies vs views.
    parts.append(text(40, 392, "Old: 399,488 window tensors cut from one array.", size=9, anchor="start", fill=MUTED))
    parts.append(text(40, 412, "New: one flat tensor; each batch is a gather view.", size=9, anchor="start", fill=MUTED))

    # Note under the worker rows: same capped dataset for every worker count.
    parts.append(text(680, 404, "64 batches, 2,048 windows", size=8, family="mono", anchor="start", fill=MUTED))
    parts.append(text(680, 440, "Batcher streams 6,242 batches in 0.796 s.", size=9, anchor="start", fill=MUTED))

    parts.append(
        text(
            40,
            504,
            "Batcher: 199,744 windows, 32 per batch. DataLoader: 2,048 windows, 64 batches.",
            size=8,
            family="mono",
            anchor="start",
            fill=MUTED,
        )
    )
    parts.append(
        legend(
            [
                ("focal", "Batcher: slice on the fly"),
                ("backend", "Old list / DataLoader"),
            ]
        )
    )
    body = "\n".join(parts)
    return svg_page(
        SLUG,
        "Measurement / Chapter 20",
        "Input pipeline cost: materialized windows vs sliced on the fly",
        "Two measured comparisons on a 200,000-token TinyStories slice: materializing 199,744 "
        "windows takes 10.78 s and 1068.2 MB while the Batcher takes 0.00 s and 0.3 MB, and the "
        "Batcher feeds 7844.1 batches per second against 2506.4, 21.6 and 16.1 for DataLoader "
        "with 0, 2 and 4 workers.",
        body,
    )
