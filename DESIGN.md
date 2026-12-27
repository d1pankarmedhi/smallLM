# smallLM 101 book site design direction

## Identity

The textbook companion to the smallLM 101 ladder. It reads like a printed
field manual: warm paper, dark ink, one burnt-tangerine accent, editorial
serif headings, careful figures. It continues the visual language already
used by the chapter diagrams (same paper, ink, accent, and display face), so
a reader moving from a page to its figure sees one artifact.

## Palette (from the diagram skin)

| Role | Value | Use |
|---|---|---|
| paper | `#f5f5f5` | page background, figure ground |
| surface | `#ffffff` | tables, code blocks, the contents rail |
| ink | `#2d3142` | body text, headings |
| muted | `#4f5d75` | secondary text, captions, nav labels |
| rule | `rgba(45,49,66,0.12)` | hairline borders |
| accent | `#bf4520` | links, active chapter, chapter numerals, one focal mark |

Contrast on paper: ink 11.4:1, muted 6.1:1, accent 4.7:1 (all pass WCAG AA).
No gradients, glows, shadows, pill badges, or decorative dots.

## Typography

| Role | Face | Why |
|---|---|---|
| display / chapter titles | Instrument Serif | matches the chapter figures |
| reading text | Source Serif 4 | long-form textbook prose needs a text serif |
| navigation, labels, tables | Geist | matches the figure UI voice, clear at small sizes |
| code, shapes, numbers | Geist Mono | identifiers and tensor shapes must line up |

Body text 19px desktop, 17px mobile, line-height 1.65. Measure capped at 68ch.

## Layout and rhythm

Desktop (>= 1040px): sticky contents rail 264px on the left, reading column
capped at 880px on the right. The chapter figure spans the full column width
(up to 960px) so the 12px labels in the figures stay legible.

Tablet and mobile: the rail collapses into a native `<details>` "Contents"
row at the top of the page. Figures and code blocks scroll inside their own
container rather than widening the page. Tap targets at least 44px.

Sections inside a chapter use different composition: a wide figure, a
two-column-at-most measured-facts table, running prose, a code block, a
pager. The rhythm alternates visual and text blocks instead of repeating one
card grid.

## Dials

ENERGY 1 / RHYTHM 2 / MOTION 1.

- ENERGY 1: a reference book, not a landing page. No hero animation, no
  marketing sections, no calls to action beyond "Start reading".
- RHYTHM 2: cover, contents, and chapter pages differ in composition; within
  a chapter, figures, tables, prose, and check-yourself blocks alternate.
- MOTION 1: hover and focus states only. No scroll reveals, no animation, no
  JavaScript. Pages render completely without script.

## Identity motif

The chapter opener: a large italic Instrument Serif chapter numeral in
accent beside the title, followed by a hairline rule. The same numeral
treatment repeats in the contents list and the ladder table, so the site is
recognizable with the logo swapped out.

## Sources of content

Every sentence on the site comes from `docs/chapters/*.md`, the measured
JSON under `results/`, or `scripts/replay_manifest.py`. Nothing is invented,
and unmeasured rows honestly say "not measured yet".
