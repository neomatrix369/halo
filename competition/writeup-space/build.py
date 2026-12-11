"""Render competition/WRITEUP.md into a static HuggingFace Space (index.html).

Run from the repository root:
uv run --no-project --python 3.12 --with markdown python competition/writeup-space/build.py
Relative links are rewritten to the public fork branch so they resolve from the Space.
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
FORK = "https://github.com/neomatrix369/halo/blob/ft-mistral/"


def rewrite_links(text: str) -> str:
    def repl(match: re.Match) -> str:
        label, target = match.groups()
        if target.startswith(("http://", "https://", "#")):
            return match.group(0)
        return f"[{label}]({FORK}{posixpath.normpath('competition/' + target)})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl, text)


def main() -> int:
    text = rewrite_links(SOURCE.read_text())
    if "HUMAN INTERVENTION" in text:
        sys.stderr.write("warning: WRITEUP.md still has <HUMAN INTERVENTION ONLY> markers\n")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    title = html.escape(text.splitlines()[0].lstrip("# "))
    OUT.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width'><title>{title}</title>"
        "<style>body{max-width:52rem;margin:2rem auto;padding:0 1rem;font:16px/1.5 system-ui,sans-serif;color:#1a1a1a}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:.3rem .6rem}pre{background:#f4f4f4;padding:.8rem;overflow-x:auto}"
        "code{font-size:.92em}</style></head><body>" + body + "</body></html>"
    )
    sys.stderr.write(f"wrote {OUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
