# Writing guide for the chapter pages

`docs/chapters/<chapter_id>.md` is the source for both the Markdown pages
and the GitHub Pages textbook. Every chapter follows the same skeleton so a
beginner can read the book in any order or straight through.

## Required skeleton

```markdown
# Chapter NN: Title

**Diagram:** [open the figure](../diagrams/<chapter_id>.html)

## First principles

Start from the simplest version of the problem. Define every term a beginner
needs the first time it appears (token, embedding, logit, softmax, loss,
gradient, tensor shape). Use concrete numbers from the chapter's own code:
batch size, context size, widths, heads, layers, vocabulary size. Explain why
the obvious approach fails before introducing the fix.

## The idea

State the change in one paragraph, then the strategy in plain words. Name
the paper or idea it comes from where the chapter page already names one. Do
not add citations that are not already in the page or research notes.

## Step by step

A numbered walkthrough of the algorithm, forward pass, or experiment. Use a
small concrete example (a token id, a tensor of shape `(B, T, C)`, a score
before and after a transform). Include a short ASCII pseudocode block where
the chapter has real steps. Keep formulas ASCII: `sqrt(d)`, `x^2`, `exp`.

## What changed in the code

Point at the file and the lines that carry the change. Quote the few config
values or tensor shapes a reader should look for. For the script-only
chapters (00, 01, 20, 21) describe what the script does instead.

## Result

Keep the measured table exactly as it is now (same numbers, same fields). If
the chapter has no measured row yet, say so in one sentence. After the table,
one short paragraph interpreting the number: compare with chapter 04's
0.8665, state the seed noise caveat when the difference is under 0.002, and
say what should change the reader's mind.

## Run it

Keep the exact commands that are there now.

## What to notice

Two to four short paragraphs on pitfalls, misconceptions, and how the idea
shows up in larger models. Ground every claim in the chapter's code or
measured result.

## Paper

Cite the primary paper (authors, year, title, link) and one or two supporting
references. Say what the paper introduced and what it reported that matters
here; do not invent results. Then put the exact marker line
`**Paper figure:** [open the figure](../diagrams/<chapter_id>_paper.html)` and
one or two sentences explaining the mechanism diagram and how it maps to the
chapter's code. If the diagram redraws a figure from the paper, name the
figure only after checking the paper. See `scripts/diagram_specs/PAPER_PLAN.md`
for the exact sources by chapter and the diagram rules.

```

## Rules

- ASCII only. No em dashes, no unicode arrows, no multiplication sign, no
  emoji. Write `x` for multiplication, `->` for maps to.
- Follow the anti-slop copywriting rules: no filler openers ("Let's dive in",
  "In this chapter we will"), no hype words (powerful, seamless, robust,
  game-changer), no forced triads, no "not just X, it's Y", no theatrical
  takeaway lines ("Read that again"), no synonym cycling, no fake ranges.
  Plain sentences, direct verbs, specific numbers.
- Never invent a number. Every shape, parameter count, and score must come
  from the chapter's code (you can import the model and print shapes or
  parameter counts), `results/<id>.json`, `docs/RESULTS.md`, or the existing
  page. If a number is not available, describe it qualitatively or leave it
  out.
- Keep the `**Diagram:**` line exactly as it is. Do not edit diagrams, code,
  results, README, or other chapters.
- Keep the measured Result table numbers exactly as they are.
- Length: roughly 500 to 800 words of prose per chapter, plus the table and
  commands. Padding is a failure; every paragraph should teach one thing.
- Verify before reporting: the file is ASCII, has no em dash, keeps all
  required headings, keeps the Diagram link, and the Result table values are
  unchanged.
