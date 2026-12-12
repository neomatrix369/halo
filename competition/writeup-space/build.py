"""Render competition/WRITEUP.md into a static HuggingFace Space (index.html).

Run from the repository root:
uv run --no-project --python 3.12 --with markdown python competition/writeup-space/build.py
Relative links point at the public fork branch so they resolve from the Space.
"""

import html
import posixpath
import re
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "competition" / "WRITEUP.md"
OUT = Path(__file__).resolve().parent / "index.html"
SPACE_SOURCE = OUT.parent / "WRITEUP.md"
EVIDENCE = "https://github.com/neomatrix369/halo/blob/ft-mistral/"
CARDS = (
    ("01-start.html", "The starting point", "A Python program, a model prediction, and an exact-match check."),
    ("02-pivot.html", "The data pivot", "Four training examples changed after the first error review."),
    ("03-milestones.html", "The path to release", "A visual timeline from the pilot to the selected adapter."),
    ("04-current-state.html", "The honest result", "Historical gains, the sealed test, and what remains open."),
)


def rewrite_links(text: str) -> str:
    def repl(match: re.Match) -> str:
        label, target = match.groups()
        if target.startswith(("http://", "https://", "#")):
            return match.group(0)
        return f"[{label}]({EVIDENCE}{posixpath.normpath('competition/' + target)})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl, text)


def render_story_cards() -> str:
    cards = []
    for filename, title, summary in CARDS:
        cards.append(
            "<li class='story-card'>"
            f"<img src='cards/{filename.removesuffix('.html')}.webp' "
            f"alt='Preview of {title}' width='960' height='540' loading='lazy'>"
            f"<div class='story-caption'><h3><a href='cards/{filename}'>{title}</a></h3>"
            f"<p>{summary}</p></div></li>"
        )
    return (
        "<section class='story-deck' id='story-cards' aria-labelledby='story-title'>"
        "<div class='story-inner'><h2 id='story-title'>The project in four frames</h2>"
        "<p>Start here for the visual version. Open a card to read it full size, then return for the evidence.</p>"
        f"<ol class='story-grid'>{''.join(cards)}</ol></div></section>"
    )


def copy_story_cards() -> None:
    destination = OUT.parent / "cards"
    destination.mkdir(exist_ok=True)
    for filename, _, _ in CARDS:
        (destination / filename).write_bytes((ROOT / "flashcards" / filename).read_bytes())


def render_page(text: str, body: str) -> str:
    intro, chapters = body.split("<h2 ", 1)
    title = html.escape(text.splitlines()[0].lstrip("# "))
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='description' content='An evidence-backed Halo SFT pilot for exact Python output prediction.'>"
        f"<title>{title}</title><link rel='stylesheet' href='style.css'></head><body>"
        "<nav aria-label='Page sections'><a class='brand' href='#top'>PY / OUTPUT</a>"
        "<div><a href='#story-cards'>Story cards</a><a href='#results'>Results</a>"
        "<a href='#method'>Method</a><a href='#limitations'>Limits</a>"
        "<a href='#how-to-reproduce'>Reproduce</a></div></nav>"
        f"<header class='hero' id='top'><div class='hero-inner'>{intro}</div></header>"
        f"{render_story_cards()}<main id='content'><h2 {chapters}</main>"
        "<footer><a href='#top'>Back to top</a> · Team lead: @neomatrix369</footer></body></html>"
    )


def main() -> int:
    text = rewrite_links(SOURCE.read_text())
    if "HUMAN INTERVENTION" in text:
        raise ValueError("Remove publication placeholders before building the public Space")
    SPACE_SOURCE.write_text(text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    body = re.sub(
        r'<a href="(https?://)',
        r'<a target="_blank" rel="noopener noreferrer" href="\1',
        body,
    )
    OUT.write_text(render_page(text, body))
    copy_story_cards()
    sys.stderr.write(f"wrote {OUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
