"""Render competition/WRITEUP.md into a static HuggingFace Space (index.html).

Run from the repository root:
uv run --no-project --python 3.12 --with markdown python competition/writeup-space/build.py
Relative links point at the private branch until the public fork is published.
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
EVIDENCE = "https://github.com/neomatrix369/halo-private/blob/ft-mistral/"


def rewrite_links(text: str) -> str:
    def repl(match: re.Match) -> str:
        label, target = match.groups()
        if target.startswith(("http://", "https://", "#")):
            return match.group(0)
        return f"[{label}]({EVIDENCE}{posixpath.normpath('competition/' + target)})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl, text)


def main() -> int:
    text = rewrite_links(SOURCE.read_text())
    if "HUMAN INTERVENTION" in text:
        raise ValueError("Remove publication placeholders before building the public Space")
    SPACE_SOURCE.write_text(text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"])
    intro, chapters = body.split("<h2 ", 1)
    title = html.escape(text.splitlines()[0].lstrip("# "))
    OUT.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='description' content='An evidence-backed Halo SFT pilot for exact Python output prediction.'>"
        f"<title>{title}</title><link rel='stylesheet' href='style.css'></head><body>"
        "<nav aria-label='Page sections'><a class='brand' href='#top'>PY / OUTPUT</a>"
        "<div><a href='#results'>Results</a><a href='#method'>Method</a>"
        "<a href='#limitations'>Limits</a><a href='#how-to-reproduce'>Reproduce</a></div></nav>"
        f"<header class='hero' id='top'><div class='hero-inner'>{intro}</div></header>"
        f"<main id='content'><h2 {chapters}</main>"
        "<footer><a href='#top'>Back to top</a> · Team lead: @neomatrix369</footer></body></html>"
    )
    sys.stderr.write(f"wrote {OUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
