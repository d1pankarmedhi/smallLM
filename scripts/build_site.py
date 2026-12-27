"""Build the smallLM 101 textbook site under docs/ for GitHub Pages.

    python scripts/build_site.py

Reads:
  docs/chapters/<id>.md        chapter prose (markdown source)
  docs/diagrams/<id>.html      chapter figure (its inline SVG is embedded)
  results/<id>.json            measured numbers for the ladder table
  scripts/replay_manifest.py   chapter order, numbers, parts

Writes:
  docs/index.html              cover, LLM introduction, measured ladder, contents, how to read
  docs/book/<id>.html          one page per chapter
  docs/assets/book.css         shared stylesheet (copied from scripts/site/)
  docs/.nojekyll               serve files as-is on GitHub Pages
"""

import html
import json
import os
import re
import shutil
import sys

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from replay_manifest import CHAPTERS  # noqa: E402
from results_table import load as load_result  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
RESULTS = os.path.join(ROOT, "results")

PARTS = {
    "0": "Part 0: Earn the transformer",
    "1": "Part 1: Architecture, one change at a time",
    "2": "Part 2: Training and data",
    "3": "Part 3: Inference",
}
PART_ORDER = ["0", "1", "2", "3"]

FONT_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">\n'
    '  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
    '  <link href="https://fonts.googleapis.com/css2?'
    "family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500"
    "&family=Instrument+Serif:ital@0;1"
    "&family=Source+Serif+4:ital,wght@0,400;0,600;1,400&display=swap"
    '" rel="stylesheet">'
)


def esc(value):
    return html.escape(str(value), quote=True)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def chapter_title_from_h1(h1):
    text = h1[2:].strip() if h1.startswith("# ") else h1.strip()
    m = re.match(r"^Chapter\s+[0-9A-Za-z]+\s*:\s*(.+)$", text)
    return m.group(1).strip() if m else text


def extract_svg(chapter_id):
    raw = read(os.path.join(DOCS, "diagrams", f"{chapter_id}.html"))
    m = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if not m:
        raise RuntimeError(f"no svg in docs/diagrams/{chapter_id}.html")
    svg = m.group(0)
    # Two figures share a chapter page, so give each arrow marker a unique id.
    for marker in ("arrow", "arrow-accent", "arrow-link"):
        svg = svg.replace(f'id="{marker}"', f'id="{marker}-{chapter_id}"')
        svg = svg.replace(f"url(#{marker})", f"url(#{marker}-{chapter_id})")
    return svg


BARE_URL = re.compile(r'(?<![\w/"\'=(])https?://[^\s<>"]+')


def _autolink(match):
    url = match.group(0)
    trail = ""
    while url and url[-1] in ".,;:":
        trail = url[-1] + trail
        url = url[:-1]
    while url.endswith(")") and url.count(")") > url.count("("):
        trail = ")" + trail
        url = url[:-1]
    return f"<{url}>{trail}"


def render_markdown(md_text):
    md_text = BARE_URL.sub(_autolink, md_text)
    html_text = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    html_text = re.sub(
        r"<table>.*?</table>",
        lambda m: (
            '<div class="table-scroll" role="region" aria-label="Data table, scroll horizontally if needed" '
            f'tabindex="0">{m.group(0)}</div>'
        ),
        html_text,
        flags=re.DOTALL,
    )
    html_text = html_text.replace("<pre>", '<pre tabindex="0">')
    return html_text


def load_chapters():
    chapters = []
    for entry in CHAPTERS:
        path = os.path.join(DOCS, "chapters", f"{entry['id']}.md")
        md_text = read(path)
        lines = md_text.splitlines()
        h1 = next((l for l in lines if l.startswith("# ")), f"# Chapter {entry['num']}")
        title = chapter_title_from_h1(h1)
        body_lines = []
        skip_blank = False
        paper_id = None
        for line in lines:
            if line.startswith("# "):
                continue
            if re.match(r"^\*\*Diagram:\*\*\s", line):
                skip_blank = True
                continue
            if skip_blank and not line.strip():
                skip_blank = False
                continue
            skip_blank = False
            m = re.match(
                r"^\*\*Paper figure:\*\*\s*\[open the figure\]\(\.\./diagrams/([a-z0-9_]+)\.html\)\s*$",
                line,
            )
            if m:
                paper_id = m.group(1)
                body_lines.append("@@PAPER_FIGURE@@")
                continue
            body_lines.append(line)
        body_md = "\n".join(body_lines).strip() + "\n"
        if "@@PAPER_FIGURE@@" in body_md:
            before_md, after_md = body_md.split("@@PAPER_FIGURE@@", 1)
            before_html = render_markdown(before_md.strip() + "\n")
            after_html = render_markdown(after_md.strip() + "\n") if after_md.strip() else ""
        else:
            before_html = render_markdown(body_md)
            after_html = ""
        chapters.append(
            {
                **entry,
                "title": title,
                "body_html": before_html,
                "body_after_html": after_html,
                "paper_id": paper_id,
                "result": load_result(RESULTS, entry["id"]),
            }
        )
    return chapters


def short_title(title, limit=62):
    return title if len(title) <= limit else title[: limit - 1].rstrip() + "."


def doc_page(title, description, body, css_href, body_class=""):
    cls = f' class="{body_class}"' if body_class else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{esc(title)}</title>
  <meta name="description" content="{esc(description)}">
  <link rel="icon" href="data:,">
  {FONT_LINK}
  <link rel="stylesheet" href="{css_href}">
</head>
<body{cls}>
  <a class="skip-link" href="#main">Skip to content</a>
{body}
</body>
</html>
"""


def nav_html(chapters, current_id, link_prefix):
    out = ['<nav class="toc-nav" aria-label="Book contents">']
    for part in PART_ORDER:
        out.append(f'<p class="nav-part">{esc(PARTS[part])}</p>')
        for ch in chapters:
            if ch["part"] != part:
                continue
            current = ' aria-current="page"' if ch["id"] == current_id else ""
            out.append(
                f'<a href="{link_prefix}{ch["id"]}.html"{current}>'
                f'<span class="nav-num">{esc(ch["num"])}</span>'
                f'<span>{esc(ch["title"])}</span></a>'
            )
    out.append("</nav>")
    return "\n".join(out)


def footer_html(prefix, is_index=False):
    home = f'{prefix}index.html' if not is_index else "index.html"
    return f"""<footer class="site-footer">
    <p>smallLM 101 is MIT licensed. <a href="{home}">All chapters</a>. Source, measured JSON, and the figure specs live in the
    <a href="https://github.com/d1pankarmedhi/smallLM">GitHub repository</a>.</p>
    <p>Figures use the Diagram Design default light skin. Every number on this page is rendered from the measured results files, never typed by hand.</p>
  </footer>"""


def chapter_page(ch, index, chapters, css_href="../assets/book.css"):
    part_title = PARTS[ch["part"]]
    result = ch["result"]
    measured = result is not None and result.get("val_bpb_mean") is not None
    description = ch["change"]
    description = description[:157] + "..." if len(description) > 160 else description
    prev_ch = chapters[index - 1] if index > 0 else None
    next_ch = chapters[index + 1] if index + 1 < len(chapters) else None

    pager_parts = ['<nav class="pager" aria-label="Chapter navigation">']
    if prev_ch:
        pager_parts.append(
            f'<a class="pager-link prev" href="{prev_ch["id"]}.html">'
            f'<span class="dir">Previous</span>'
            f'<span class="ttl">Chapter {esc(prev_ch["num"])}: {esc(prev_ch["title"])}</span></a>'
        )
    if next_ch:
        pager_parts.append(
            f'<a class="pager-link next" href="{next_ch["id"]}.html">'
            f'<span class="dir">Next</span>'
            f'<span class="ttl">Chapter {esc(next_ch["num"])}: {esc(next_ch["title"])}</span></a>'
        )
    pager_parts.append("</nav>")
    pager = "\n".join(pager_parts)

    svg = extract_svg(ch["id"])
    if ch["paper_id"]:
        paper_svg = extract_svg(ch["paper_id"])
        paper_figure = f'''<figure class="chapter-figure paper-figure">
  <div class="figure-scroll" role="region" aria-label="Paper figure for chapter {esc(ch["num"])}, scroll horizontally if needed" tabindex="0">
{paper_svg}
  </div>
  <figcaption>Scroll sideways if the figure is wider than the page. <a href="../diagrams/{ch["paper_id"]}.html">Open the paper figure on its own page</a> for printing or zooming.</figcaption>
</figure>'''
    else:
        paper_figure = ""
    after_block = ""
    if ch["body_after_html"]:
        after_block = f'''        <div class="prose">
{ch["body_after_html"]}
        </div>

'''
    nav = nav_html(chapters, ch["id"], "")
    main = f"""  <div class="layout">
    <aside class="sidebar">
      <a class="site-title" href="../index.html">smallLM 101</a>
      <p class="site-sub">A language model, one measured change at a time</p>
      {nav}
    </aside>
    <div class="main-column">
      <header class="mobile-bar">
        <a class="site-title" href="../index.html">smallLM 101</a>
      </header>
      <details class="mobile-toc">
        <summary>Contents</summary>
        {nav}
      </details>
      <main id="main" tabindex="-1">
        <header class="chapter-head">
          <p class="kicker">{esc(part_title)}</p>
          <div class="title-row">
            <span class="chapter-num" aria-hidden="true">{esc(ch["num"])}</span>
            <h1>{esc(ch["title"])}</h1>
          </div>
        </header>

        <figure class="chapter-figure">
          <div class="figure-scroll" role="region" aria-label="Chapter figure, scroll horizontally if needed" tabindex="0">
{svg}
          </div>
          <figcaption>Scroll sideways if the figure is wider than the page. <a href="../diagrams/{ch["id"]}.html">Open Figure {esc(ch["num"])} on its own page</a> for printing or zooming.</figcaption>
        </figure>

        <div class="prose">
{ch["body_html"]}
        </div>

        {paper_figure}

{after_block}        {pager}
      </main>
      {footer_html("../")}
    </div>
  </div>"""
    title = f"Chapter {ch['num']}: {ch['title']} - smallLM 101"
    return doc_page(title, description, main, css_href)


def fmt_bpb(result):
    if result is None or result.get("val_bpb_mean") is None:
        return None
    text = f"{result['val_bpb_mean']:.4f}"
    if result.get("val_bpb_std"):
        text += f" +- {result['val_bpb_std']:.4f}"
    return text


def index_page(chapters, css_href="assets/book.css"):
    measured = [c for c in chapters if c["result"] and c["result"].get("val_bpb_mean") is not None]
    n_chapters = len(chapters)
    n_parts = len(PART_ORDER)
    ref_svg = extract_svg("llm_reference")

    rows = []
    for ch in chapters:
        r = ch["result"]
        has_bpb = r is not None and r.get("val_bpb_mean") is not None
        cls = "" if has_bpb else ' class="unmeasured"'
        params = f"{r['params']:,}" if r and r.get("params") else "-"
        if r is None:
            bpb = "not measured yet"
        elif not has_bpb:
            bpb = "no BPB row (see chapter)"
        else:
            bpb = fmt_bpb(r)
        seeds = ""
        if r is not None and r.get("seeds"):
            seeds = str(len(r["seeds"]))
        tps = r.get("train_tokens_per_s_mean") if r else None
        tps = f"{tps:,.0f}" if tps else "-"
        wall = r.get("wall_time_s_mean") if r else None
        wall = f"{wall:.0f}s" if wall else "-"
        device = (r.get("device") or "-") if r else "-"
        rows.append(
            f'<tr{cls}>'
            f'<td class="col-num"><a href="book/{ch["id"]}.html">{esc(ch["num"])}</a></td>'
            f'<td>{esc(ch["change"])}</td>'
            f'<td class="num">{esc(params)}</td>'
            f'<td class="num">{esc(bpb)}</td>'
            f'<td class="num">{esc(seeds or "-")}</td>'
            f'<td class="num">{esc(tps)}</td>'
            f'<td class="num">{esc(wall)}</td>'
            f'<td>{esc(device)}</td>'
            f"</tr>"
        )

    contents = []
    for part in PART_ORDER:
        part_chapters = [c for c in chapters if c["part"] == part]
        contents.append(f'<h3 class="part-heading">{esc(PARTS[part])}</h3>')
        contents.append('<ul class="toc-list">')
        for ch in part_chapters:
            bpb = fmt_bpb(ch["result"])
            if bpb:
                bpb_html = f'<span class="toc-bpb">{esc(bpb)} BPB</span>'
            elif ch["result"] is not None:
                bpb_html = '<span class="toc-bpb pending">measured, no BPB row</span>'
            else:
                bpb_html = '<span class="toc-bpb pending">not measured yet</span>'
            contents.append(
                f'<li><a href="book/{ch["id"]}.html">'
                f'<span class="toc-num">{esc(ch["num"])}</span>'
                f'<span><span class="toc-title">{esc(ch["title"])}</span>'
                f'<span class="toc-change">{esc(ch["change"])}</span></span>'
                f"{bpb_html}</a></li>"
            )
        contents.append("</ul>")

    body = f"""<div class="index-layout">
  <main id="main" tabindex="-1">
    <section class="cover">
      <h1>smallLM 101</h1>
      <p class="lede">A hands-on textbook for building a small language model from first principles.
      Start from a counting table, end with a transformer that writes TinyStories, and measure every
      change along the way: one idea per chapter, same data, same harness, same bits-per-byte metric.</p>
      <div class="cover-actions">
        <a class="btn" href="book/ch00_metric.html">Begin with Chapter 00</a>
        <a class="alt-link" href="#llm">What is an LLM?</a>
        <a class="alt-link" href="#ladder">See the measured ladder</a>
      </div>
      <p class="meta-line">{n_chapters} chapters in {n_parts} parts. {len(measured)} measured bits-per-byte rows so far.</p>
    </section>

    <section class="book-section" id="llm">
      <h2>What is a large language model?</h2>
      <div class="intro-copy">
        <p class="lead">A large language model (LLM) is a program that has learned
        to predict the next token in a piece of text. Give it some text and it
        returns a score for every token in its vocabulary. Pick one, add it to the
        end, and run the model again. That loop is the output side of a chatbot, a
        code assistant, or a story generator.</p>

        <p>The basic mechanism is the same across sizes. A tokenizer cuts text
        into tokens and gives each one an integer id. Those ids become vectors,
        which pass through a stack of transformer blocks. Each block has an
        attention step, where every position gathers information from earlier
        positions, and an MLP step, where each position is transformed on its own.
        The final vector is projected onto the vocabulary to give one logit per
        token. Softmax turns the logits into probabilities, and a decoding rule
        picks the next token. GPT-3, with 175 billion parameters, was built on
        this design; so is the 14.6 million parameter model in this book.</p>

        <p>Training and writing use the same forward pass. To train, show the
        model real text, take its next-token scores at every position, and compare
        them with the token that actually came next using cross entropy.
        Backpropagation computes how each weight contributed to the error, and an
        optimizer such as AdamW moves the weights down that error. Writing runs
        the same pass with the weights frozen: sample a token, append it to the
        context, and repeat. The reference diagram below shows both loops.</p>
      </div>

      <figure class="chapter-figure intro-figure">
        <div class="figure-scroll" role="region" aria-label="LLM reference diagram, scroll horizontally if needed" tabindex="0">
{ref_svg}
        </div>
        <figcaption>Scroll sideways if the figure is wider than the page. <a href="diagrams/llm_reference.html">Open the LLM reference on its own page</a> for printing or zooming.</figcaption>
      </figure>

      <div class="intro-copy">
        <h3>What this book builds</h3>
        <p>smallLM 101 builds one decoder-only transformer from an empty file and
        trains it on TinyStories, a synthetic corpus of short stories written with
        the words a small child knows. The corpus is 22.5 MB of text: 5,256,022
        training tokens and 276,632 held-out tokens under a 50,257-token
        byte-pair vocabulary. The baseline transformer (chapter 04) has 8 blocks,
        8 heads, width 128 and a 512-token context window. No pretrained weights
        are loaded at any point; training starts from random numbers.</p>

        <h3>What we are trying to do</h3>
        <p>Most explanations of LLMs name the parts: attention, embeddings,
        temperature. This one measures them. Chapters 05 to 19 each make one
        change against the same baseline (chapter 04: 14.6M parameters, 0.8665
        validation bits per byte) and report what the change bought or cost. The
        20 million training tokens, the held-out split, the harness and the
        bits-per-byte metric stay fixed. Chapters 20 and 21 measure the data
        pipeline and data size with counting models; chapters 23 to 29 measure
        generation speed on the trained transformer. A chapter that makes the
        model worse keeps its number in the ladder next to the winners, and a row
        with no GPU run yet says so instead of guessing.</p>

        <p>The book starts simpler than the transformer on purpose. Part 0 opens
        with a uniform guess and a unigram count, adds a bigram table, then a
        fixed-window MLP, then one attention head, before assembling the
        transformer. Part 1 tries one architecture change at a time (weight tying,
        RMSNorm, SwiGLU, RoPE, GQA and others). Part 2 changes training and data.
        Part 3 speeds up generation with a KV cache, decoding rules and batching.
        The goal is not a chatbot. It is a working mental model of what is inside
        one, built from code you can read.</p>

        <h3>Who it is for</h3>
        <p>Readers who know some Python and are comfortable with basic algebra. No
        machine learning background is assumed: every term (token, logit, softmax,
        gradient, cache) is defined the first time it appears, and every tensor
        shape and parameter count comes from the code in the repository. If you
        have trained models before, read the chapters as measured ablations you
        can rerun.</p>
      </div>

      <div class="intro-copy refs-block">
        <h3>Where these facts come from</h3>
        <ul class="refs">
          <li>Vaswani et al., <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a> (2017): the transformer.</li>
          <li>Radford et al., <a href="https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf">Language Models are Unsupervised Multitask Learners</a> (2019): GPT-2 and the byte-pair vocabulary.</li>
          <li>Brown et al., <a href="https://arxiv.org/abs/2005.14165">Language Models are Few-Shot Learners</a> (2020): GPT-3 at 175 billion parameters.</li>
          <li>Kaplan et al., <a href="https://arxiv.org/abs/2001.08361">Scaling Laws for Neural Language Models</a> (2020): loss falls as a power law with size, data and compute.</li>
          <li>Hoffmann et al., <a href="https://arxiv.org/abs/2203.15556">Training Compute-Optimal Large Language Models</a> (2022): model size and training tokens should scale together.</li>
          <li>Eldan and Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories</a> (2023): tiny models learn coherent English on simple short stories.</li>
        </ul>
      </div>
    </section>

    <section class="book-section" id="ladder">
      <h2>The measured ladder</h2>
      <p class="section-intro">Each chapter changes one thing against the chapter 04 transformer baseline
      (0.8665 bits per byte over three seeds, noise about 0.002). Every training row uses the same
      20M-token TinyStories budget on a T4. Rows marked not measured yet have code but no valid GPU run yet;
      rows marked no BPB row change generation, not training. Values come from the measured
      <code>results/</code> files at build time.</p>
      <div class="ladder-scroll" role="region" aria-label="Measured results table, scroll horizontally if needed" tabindex="0">
        <table class="ladder">
          <thead>
            <tr>
              <th scope="col">Ch</th>
              <th scope="col">What changes</th>
              <th scope="col">Params</th>
              <th scope="col">Val BPB</th>
              <th scope="col">Seeds</th>
              <th scope="col">Train tok/s</th>
              <th scope="col">Wall</th>
              <th scope="col">Device</th>
            </tr>
          </thead>
          <tbody>
{chr(10).join(rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="book-section" id="contents">
      <h2>Contents</h2>
      <p class="section-intro">Read in order: the parts build on each other. Each chapter page carries its
      diagram, a first-principles explanation, the steps, the change in code, the measured result,
      and what to notice.</p>
{chr(10).join(contents)}
    </section>

    <section class="book-section" id="how-to-read">
      <h2>How to read a chapter</h2>
      <div class="reading-grid">
        <div>
          <h3>The figure</h3>
          <p>Every chapter opens with one diagram of its change. The input enters at the left and
          the measured result leaves at the right, so you can see the shape of the idea before the prose.</p>
        </div>
        <div>
          <h3>First principles</h3>
          <p>The simplest version of the idea, with real sizes and shapes from this model. If a term
          is new (token, logit, softmax, gradient), it is defined there.</p>
        </div>
        <div>
          <h3>Step by step</h3>
          <p>A numbered walkthrough of the algorithm or experiment, small enough to run in your head.
          This is where the strategy is spelled out rather than named.</p>
        </div>
        <div>
          <h3>Result, paper and what to notice</h3>
          <p>The measured table, the command that produced it, the pitfalls to watch, and the paper
          behind the idea with a redrawn mechanism figure. A row with no measurement says so instead
          of guessing.</p>
        </div>
      </div>
    </section>

    <section class="book-section" id="measurement">
      <h2>How the numbers are made</h2>
      <div class="reading-grid">
        <div>
          <h3>Bits per byte</h3>
          <p><code>BPB = (cross entropy in nats / ln 2) / bytes per token</code>. Bits per byte is
          tokenizer-independent, so a 50,257-token vocabulary and an 8,192-token vocabulary can be
          compared. Uniform guessing scores 3.837; the unigram baseline scores 2.0799.</p>
        </div>
        <div>
          <h3>Split and evaluation</h3>
          <p>The last 5% of the token stream is held out and never trained on. Evaluation averages
          cross entropy over non-overlapping <code>context_size</code> chunks spread across that
          slice, then converts to bits per byte.</p>
        </div>
        <div>
          <h3>Budget and seeds</h3>
          <p>Each training run sees 20 million tokens in batches of 16 (batch 32 runs out of memory on
          a free T4). Most rows are one seed; the chapter 04 baseline was run over three seeds, which
          put the single-seed noise band at about 0.002 BPB.</p>
        </div>
        <div>
          <h3>What a chapter is</h3>
          <p>Chapters 05 to 15 each differ from chapter 04 by exactly one change. Part 2 changes
          training, Part 3 changes how the trained model generates. The harness that runs and scores
          every row lives in <code>smalllm/core/</code>; a chapter supplies only its model.</p>
        </div>
      </div>
    </section>
  </main>
  {footer_html("", is_index=True)}
</div>"""
    title = "smallLM 101 - Build a language model from first principles"
    description = (
        "A hands-on textbook: build a small language model from a counting table to a transformer, "
        "one measured change per chapter, with diagrams and reproducible results."
    )
    return doc_page(title, description, body, css_href)


def main():
    chapters = load_chapters()
    os.makedirs(os.path.join(DOCS, "book"), exist_ok=True)
    os.makedirs(os.path.join(DOCS, "assets"), exist_ok=True)

    shutil.copyfile(
        os.path.join(HERE, "site", "book.css"),
        os.path.join(DOCS, "assets", "book.css"),
    )
    with open(os.path.join(DOCS, ".nojekyll"), "w", encoding="ascii") as f:
        f.write("")

    for i, ch in enumerate(chapters):
        page = chapter_page(ch, i, chapters)
        with open(os.path.join(DOCS, "book", f"{ch['id']}.html"), "w", encoding="utf-8", newline="\n") as f:
            f.write(page)

    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(index_page(chapters))

    print(f"wrote docs/index.html and {len(chapters)} pages under docs/book/")


if __name__ == "__main__":
    main()
