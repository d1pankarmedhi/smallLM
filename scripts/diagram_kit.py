"""Helpers that emit Diagram Design markup in the default light skin.

Every chapter diagram under docs/diagrams/ was written with these helpers and
then checked with the diagram-design sanity scripts (self_check.py and
verify_geometry.py). Keep the defaults here in sync with that skill's
style-guide.md: white-smoke paper, jet-black ink, burnt-tangerine accent.
"""

PAPER = "#f5f5f5"
INK = "#2d3142"
MUTED = "#4f5d75"
SOFT = "#5a6580"
ACCENT = "#bf4520"
ACCENT_TINT = "rgba(191,69,32,0.08)"
LINK = "#2e5aa8"
WHITE = "#ffffff"

FONT_SANS = "'Geist', system-ui, sans-serif"
FONT_MONO = "'Geist Mono', ui-monospace, monospace"
FONT_SERIF = "'Instrument Serif', 'Noto Serif', serif"

FONT_LINK = (
    '<link href="https://fonts.googleapis.com/css2?'
    "family=Instrument+Serif:ital@0;1&family=Geist:wght@400;500;600"
    '&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">'
)

KINDS = {
    "focal": (ACCENT_TINT, ACCENT, None),
    "backend": (WHITE, INK, None),
    "store": ("rgba(45,49,66,0.05)", MUTED, None),
    "input": ("rgba(79,93,117,0.10)", SOFT, None),
    "external": ("rgba(45,49,66,0.03)", "rgba(45,49,66,0.30)", None),
    "optional": ("rgba(45,49,66,0.02)", "rgba(45,49,66,0.20)", "4,3"),
    "accent-store": ("rgba(191,69,32,0.08)", ACCENT, None),
}


def esc(text):
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def text(x, y, s, size=12, weight=None, family="sans", anchor="middle", fill=INK, ls=None):
    fam = {"sans": FONT_SANS, "mono": FONT_MONO, "serif": FONT_SERIF}[family]
    w = f' font-weight="{weight}"' if weight else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    return (
        f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}"{w} '
        f'font-family="{fam}" text-anchor="{anchor}"{l}>{esc(s)}</text>'
    )


def node(x, y, w, h, name, sub=None, tag=None, kind="backend", name_size=12):
    fill, stroke, dash = KINDS[kind]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{PAPER}"/>']
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1"{dash_attr}/>'
    )
    cx = x + w // 2
    if tag:
        tw = max(24, ((int(len(tag) * 4.4 + 12) + 3) // 4) * 4)
        stroke_op = "rgba(45,49,66,0.22)" if kind in ("backend", "external", "optional") else stroke
        out.append(
            f'<rect x="{x + 8}" y="{y + 6}" width="{tw}" height="12" rx="2" '
            f'fill="transparent" stroke="{stroke_op}" stroke-width="0.8"/>'
        )
        out.append(
            f'<text x="{x + 8 + tw // 2}" y="{y + 15}" fill="{stroke}" font-size="7" '
            f'font-family="{FONT_MONO}" text-anchor="middle" letter-spacing="0.08em">{esc(tag)}</text>'
        )
    if sub:
        out.append(text(cx, y + h // 2 + 4, name, size=name_size, weight=600))
        out.append(text(cx, y + h // 2 + 20, sub, size=9, family="mono", fill=MUTED))
    else:
        out.append(text(cx, y + h // 2 + 4, name, size=name_size, weight=600))
    return "\n".join(out)


def _unit(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = abs(dx) + abs(dy)
    if n == 0:
        return (0.0, 0.0)
    return (dx / n, dy / n)


def orth(points, r=8):
    """Rounded orthogonal path through the given points."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    d = f"M {pts[0][0]:g},{pts[0][1]:g}"
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        v1 = _unit(p0, p1)
        v2 = _unit(p1, p2)
        l1 = abs(p1[0] - p0[0]) + abs(p1[1] - p0[1])
        l2 = abs(p2[0] - p1[0]) + abs(p2[1] - p1[1])
        rr = min(r, l1 / 2.0, l2 / 2.0)
        sx, sy = p1[0] - v1[0] * rr, p1[1] - v1[1] * rr
        ex, ey = p1[0] + v2[0] * rr, p1[1] + v2[1] * rr
        d += f" L {sx:g},{sy:g} Q {p1[0]:g},{p1[1]:g} {ex:g},{ey:g}"
    d += f" L {pts[-1][0]:g},{pts[-1][1]:g}"
    return d


def arrow(points, color=MUTED, marker="arrow", dashed=False, width=1.2, r=8):
    dash_attr = ' stroke-dasharray="4,3"' if dashed else ""
    return (
        f'<path d="{orth(points, r)}" fill="none" stroke="{color}" '
        f'stroke-width="{width}"{dash_attr} marker-end="url(#{marker})"/>'
    )


def label_h(cx, y, s, color=MUTED):
    """Label for a horizontal connector at height y: mask ends 8px above it."""
    t = str(s).upper()
    w = max(24, ((int(len(t) * 4.96 + 12) + 3) // 4) * 4)
    x = cx - w // 2
    return (
        f'<rect x="{x}" y="{y - 20}" width="{w}" height="12" rx="2" fill="{PAPER}"/>'
        + text(cx, y - 11, t, size=8, family="mono", fill=color, ls="0.06em")
    )


def label_v(x, cy, s, side="right", color=MUTED):
    """Label beside a vertical connector at x: mask starts 8px from the line."""
    t = str(s).upper()
    w = max(24, ((int(len(t) * 4.96 + 12) + 3) // 4) * 4)
    mx = x + 8 if side == "right" else x - 8 - w
    return (
        f'<rect x="{mx}" y="{cy - 6}" width="{w}" height="12" rx="2" fill="{PAPER}"/>'
        + text(mx + w // 2, cy + 3, t, size=8, family="mono", fill=color, ls="0.06em")
    )


def zone(x, y, w, h, label):
    lw = max(32, ((int(len(label) * 5.6 + 12) + 3) // 4) * 4)
    lx = x + 8
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        f'fill="rgba(45,49,66,0.02)" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>'
        f'<rect x="{lx}" y="{y + 4}" width="{lw}" height="12" rx="2" fill="{PAPER}"/>'
        + text(lx + lw // 2, y + 13, label, size=7, family="mono", fill=SOFT, ls="0.14em")
    )


def legend(items, y=528, left=40, right=920):
    """items: list of (kind, caption) or (kind, caption, color)."""
    out = [f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="rgba(45,49,66,0.10)" stroke-width="0.8"/>']
    out.append(text(left, y + 18, "LEGEND", size=8, family="mono", fill=MUTED, anchor="start", ls="0.18em"))
    x = left + 76
    for item in items:
        kind, caption = item[0], item[1]
        if kind == "line-muted":
            out.append(f'<line x1="{x}" y1="{y + 14}" x2="{x + 28}" y2="{y + 14}" stroke="{MUTED}" stroke-width="1.2" marker-end="url(#arrow)"/>')
        elif kind == "line-accent":
            out.append(f'<line x1="{x}" y1="{y + 14}" x2="{x + 28}" y2="{y + 14}" stroke="{ACCENT}" stroke-width="1.4" marker-end="url(#arrow-accent)"/>')
        elif kind == "line-dashed":
            out.append(f'<line x1="{x}" y1="{y + 14}" x2="{x + 28}" y2="{y + 14}" stroke="{MUTED}" stroke-width="1" stroke-dasharray="4,3" marker-end="url(#arrow)"/>')
        else:
            fill, stroke, dash = KINDS[kind]
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            out.append(
                f'<rect x="{x}" y="{y + 9}" width="14" height="10" rx="2" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="1"{dash_attr}/>'
            )
        out.append(text(x + 38, y + 18, caption, size=9, fill=MUTED, anchor="start"))
        x += 38 + int(len(caption) * 5.4) + 36
    return "\n".join(out)


def svg_page(slug, eyebrow, title, desc, body, height=600):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{esc(title)} - {esc(eyebrow)}</title>
  {FONT_LINK}
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    :root {{
      --color-paper: {PAPER};
      --color-ink: {INK};
      --color-muted: {MUTED};
      --color-accent: {ACCENT};
      --font-sans: {FONT_SANS};
      --font-serif: {FONT_SERIF};
      --font-mono: {FONT_MONO};
    }}
    body {{
      font-family: var(--font-sans);
      background: var(--color-paper);
      color: var(--color-ink);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 3rem 2rem;
    }}
    .frame {{ max-width: 1040px; width: 100%; }}
    .eyebrow {{
      font-family: var(--font-mono);
      font-size: 0.66rem;
      font-weight: 500;
      letter-spacing: 0.18em;
      text-transform: uppercase;
      color: var(--color-muted);
      margin-bottom: 0.5rem;
    }}
    h1 {{
      font-family: var(--font-serif);
      font-size: clamp(1.5rem, 2.4vw + 0.75rem, 2rem);
      font-weight: 400;
      letter-spacing: -0.02em;
      line-height: 1.15;
      color: var(--color-ink);
      margin-bottom: 1.5rem;
    }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    svg {{ width: 100%; min-width: 960px; display: block; }}
    @media print {{
      .diagram-container {{ overflow-x: visible; }}
      svg {{ min-width: 0; }}
    }}
    .caption {{
      font-family: var(--font-serif);
      font-style: italic;
      font-size: 0.9rem;
      color: var(--color-muted);
      margin-top: 1rem;
    }}
  </style>
</head>
<body>
  <div class="frame">
    <p class="eyebrow">{esc(eyebrow)}</p>
    <h1>{esc(title)}</h1>
    <div class="diagram-container">
      <svg viewBox="0 0 960 {height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="{slug}-title {slug}-desc">
        <title id="{slug}-title">{esc(title)}</title>
        <desc id="{slug}-desc">{esc(desc)}</desc>
        <defs>
          <marker id="arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{MUTED}"/></marker>
          <marker id="arrow-accent" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{ACCENT}"/></marker>
          <marker id="arrow-link" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="{LINK}"/></marker>
        </defs>
        <rect width="100%" height="100%" fill="{PAPER}"/>
{body}
      </svg>
    </div>
  </div>
</body>
</html>
"""


def linear_row(specs, y=248, h=72, left=44, right=916, gap=32):
    """Lay node specs left to right. Returns (svg, boxes) with boxes (x, w, cx)."""
    n = len(specs)
    if n == 5 and gap == 32:
        w = 148
        xs = [44 + i * 180 for i in range(n)]
    elif n == 4:
        w = 196
        xs = [40 + i * 244 for i in range(n)]
    elif n == 3:
        w = 260
        xs = [40 + i * 300 for i in range(n)]
    elif n == 6:
        w = 130
        xs = [44 + i * 144 for i in range(n)]
    elif n == 2:
        w = 300
        xs = [120, 540]
    else:
        w = ((right - left - gap * (n - 1)) // n) // 4 * 4
        total = n * w + (n - 1) * gap
        start = ((960 - total) // 2) // 4 * 4
        xs = [start + i * (w + gap) for i in range(n)]
    parts = []
    boxes = []
    for spec, x in zip(specs, xs):
        if isinstance(spec, str):
            spec = {"name": spec}
        parts.append(node(x, y, w, h, **spec))
        boxes.append((x, w, x + w // 2))
    return "\n".join(parts), boxes
