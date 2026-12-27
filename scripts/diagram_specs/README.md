# Chapter diagram specs

Each module here exposes `build() -> str` and renders one figure to
`docs/diagrams/<chapter_id>.html`:

```sh
python scripts/build_diagram.py ch04_transformer
```

## Read first (Diagram Design skill)

Skill directory: `C:/Users/User/.agents/skills/diagram-design/`

- `SKILL.md` (workflow, contributor rules, connector rules, taste gate)
- `references/drawing-checklist.md`, `references/primitives-core.md`
- `references/layout-budget.md`, `references/output-spec.md`
- `references/type-architecture.md` plus the type reference for any other
  visual type used (bar, layers, tree, sequence, timeline, flowchart)

## Kit and exemplar

- `scripts/diagram_kit.py` emits the default light skin, page shell, markers,
  node boxes, orthogonal arrows, labels and legend. Do not edit it; import it.
- `scripts/diagram_specs/ch04_transformer.py` is the working exemplar.

## Checks (must report zero findings)

```sh
python C:/Users/User/.agents/skills/diagram-design/scripts/self_check.py docs/diagrams/<id>.html
python C:/Users/User/.agents/skills/diagram-design/scripts/verify_geometry.py docs/diagrams/<id>.html
```

## Rules

- Default light skin tokens only: paper #f5f5f5, ink #2d3142, muted #4f5d75,
  soft #5a6580, accent #bf4520, link #2e5aa8.
- 960 x 600 viewBox, 40px outer margin, legend strip from `legend()` at the
  bottom (only if it adds types the figure uses).
- ASCII only. No em dashes, no unicode arrows, no emoji.
- 4px grid for every box origin, size and gap. Node height 64 or 72.
- At most 9 nodes, 12 arrows, 2 focal (accent) nodes per figure.
- Arrows before nodes in the output string. Rounded orthogonal elbows only
  (`arrow()`), no diagonals, no overlapping or shared connector segments,
  attach at ports at least 8px from corners and perpendicular to the edge.
- Labels via `label_h` / `label_v` only: uppercase, 14 characters max, opaque
  mask with a 6 to 10px gap from the line, never over a node.
- Node names: short enough that a 12px Geist 600 name fits the box (about
  7.2px per character plus padding). Sublabels: 9px Geist Mono, about 5.6px
  per character.
- Every figure gets a short title and a one-sentence `<desc>` that states
  what it shows, not its geometry.
- Numbers must come from `results/<id>.json`, `docs/RESULTS.md` or the
  chapter page. Never invent a measurement.
