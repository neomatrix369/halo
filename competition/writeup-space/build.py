"""Render competition/WRITEUP.md into a static Hugging Face Space.

Run from the repository root:
uv run --no-project --python 3.12 --with markdown==3.11.4 python competition/writeup-space/build.py
"""

import hashlib
import html
import json
import re
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "competition" / "WRITEUP.md"
OUT = Path(__file__).resolve().parent / "index.html"
SPACE_SOURCE = OUT.parent / "WRITEUP.md"
SOCIAL_PROFILES = OUT.with_name("social-profiles.html")
HERO = OUT.with_name("hero.html")
COMPARISON_SCRIPT = OUT.with_name("comparison.js")
REGRESSION_MODELS = {
    "base": ("base", "ministral-baseline-v01-matched-20261209"),
    "adapter": ("v0.4.1", "ministral-sft-v041-seed42-20261210"),
}
CASE_NAMES = {
    "asyncio-gather-exception-type": "Gather exception",
    "asyncio-task-cancelled": "Task cancellation",
    "asyncio-yield-before-finish": "Yield before task finishes",
    "generator-exhaustion": "Generator exhaustion",
    "late-binding-closure": "Late-binding closure",
    "mutable-default-arg": "Mutable default argument",
    "string-lexicographic-max": "Lexicographic maximum",
    "wrong-base-case": "Recursion base case",
}
CARDS = (
    ("01-start.html", "The starting point", "A Python program, a model prediction, and an exact-match check."),
    ("02-pivot.html", "The data pivot", "Four training examples changed after the first error review."),
    ("03-milestones.html", "The path to release", "A visual timeline from the pilot to the selected adapter."),
    ("04-current-state.html", "The honest result", "Historical gains, the sealed test, and what remains open."),
)
GALLERY_URL = "https://neomatrix369-python-output-precisely.static.hf.space/#story-cards"
PLATFORM_CREDITS = (
    ("modal", "Modal", "https://x.com/modal"),
    ("huggingface", "Hugging Face", "https://x.com/huggingface"),
    ("whitecircle", "White Circle Halo", "https://x.com/whitecircle"),
    ("nvidia", "NVIDIA", "https://x.com/nvidia"),
    ("cognition", "Cognition Devin", "https://x.com/cognition"),
    ("openai", "OpenAI Codex", "https://x.com/OpenAI"),
    ("anthropic", "Anthropic Claude Code", "https://x.com/AnthropicAI"),
    ("wandb", "Weights & Biases", "https://x.com/wandb"),
    ("mistral", "Mistral AI", "https://x.com/MistralAI"),
)


def render_platform_credits() -> str:
    credits = []
    for filename, name, url in PLATFORM_CREDITS:
        logo = f"logos/{filename}.png"
        if not (OUT.parent / logo).is_file():
            raise ValueError(f"Missing platform logo: {logo}")
        credits.append(
            f'<li><a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">'
            f'<img src="{logo}" width="24" height="24" alt=""><span>{html.escape(name)}</span></a></li>'
        )
    return f'<div class="platform-credits"><p>Partners and tools</p><ul role="list">{"".join(credits)}</ul></div>'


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


def verify_previews() -> None:
    destination = OUT.parent / "cards"
    manifest = destination / "previews.json"
    if not manifest.is_file():
        raise ValueError("Render card previews before building the Space")
    previews = json.loads(manifest.read_text())
    for filename, _, _ in CARDS:
        slide = ROOT / "flashcards" / filename
        image = destination / f"{slide.stem}.webp"
        if not slide.is_file() or not image.is_file():
            raise ValueError(f"Missing card or preview for {filename}")
        digests = previews.get(filename, {})
        if digests.get("source") != hashlib.sha256(slide.read_bytes()).hexdigest():
            raise ValueError(f"Stale preview for {filename}: rerun render_previews.py")
        if digests.get("image") != hashlib.sha256(image.read_bytes()).hexdigest():
            raise ValueError(f"Changed preview for {filename}: rerun render_previews.py")


def load_regression_cases() -> list[dict]:
    output = ROOT / "competition" / "output_prediction"
    comparison = json.loads((output / "evaluation" / "v0.4-comparison.json").read_text())
    version, expected_manifest = comparison["manifests"]["regression"]
    split = output / "splits" / version
    manifest_bytes = (split / "manifest.json").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest:
        raise ValueError("Regression manifest does not match the recorded comparison")
    regression = json.loads(manifest_bytes)["splits"]["regression"]
    records = (split / regression["file"]).read_bytes()
    if hashlib.sha256(records).hexdigest() != regression["sha256"]:
        raise ValueError("Regression programs do not match the recorded manifest")
    rows = [json.loads(line) for line in records.splitlines()]
    families = {row["family"] for row in rows}
    if len(families) != len(rows) or families != CASE_NAMES.keys():
        raise ValueError("The regression comparison requires one program per displayed family")

    verdicts = {}
    for model, (version, run) in REGRESSION_MODELS.items():
        reports = comparison["runs"][version][run]["splits"]["regression"]
        first, *others = (reports[str(seed)]["correct_by_family"] for seed in comparison["evaluation_seeds"])
        if families != first.keys() or any(arm != first for arm in others):
            raise ValueError(f"Inconsistent regression verdicts for {model}")
        verdicts[model] = first

    return [
        {
            "name": CASE_NAMES[row["family"]],
            "base": bool(verdicts["base"][row["family"]]),
            "adapter": bool(verdicts["adapter"][row["family"]]),
            "code": row["code"],
            "answer": row["answer"],
        }
        for row in rows
    ]


def render_hero() -> str:
    cases = load_regression_cases()
    tiles = []
    total = len(cases)
    base_matches = sum(case["base"] for case in cases)
    adapter_matches = sum(case["adapter"] for case in cases)
    for idx, case in enumerate(cases):
        exact = case["adapter"]
        verdict = "exact" if exact else "miss"
        status = "exact match" if exact else "no exact match"
        label = html.escape(f"Case {idx + 1}, {case['name']}, {status}")
        title = html.escape(case["name"])
        tiles.append(
            f'<button type="button" data-case="{idx}" data-verdict="{verdict}" '
            f'aria-pressed="{str(idx == 0).lower()}" aria-label="{label}" title="{title}">'
            f'<span aria-hidden="true" class="case-symbol">{"✓" if exact else "×"}</span>'
            f'<span aria-hidden="true" class="case-id">{idx + 1:02}</span></button>'
        )
    first_case = cases[0]
    return HERO.read_text(encoding="utf-8").format(
        total=total,
        base_matches=base_matches,
        adapter_matches=adapter_matches,
        adapter_pct=f"{100 * adapter_matches / total:g}%",
        tiles="".join(tiles),
        first_name=html.escape(first_case["name"]),
        first_status="Exact match" if first_case["adapter"] else "No exact match",
        first_code=html.escape(first_case["code"]),
        first_answer=html.escape(first_case["answer"]),
        cases_json=json.dumps(cases).replace("<", r"\u003c"),
    )


def render_page(text: str, body: str) -> str:
    if "<h2 " not in body:
        raise ValueError("The write-up needs a level-two heading after its introduction")
    intro, chapters = body.split("<h2 ", 1)
    heading_source = text.splitlines()[0].lstrip("# ")
    title = html.escape(re.sub(r"<[^>]+>", "", heading_source))
    credits = render_platform_credits()
    intro, separator, flow = intro.partition("<!-- space-workflow -->")
    intro = intro.replace("<!-- platform-credits -->", credits)
    compare_nav = workflow = script = ""
    if separator:
        intro = render_hero() + credits
        workflow = f"<div class='preview-workflow'><div class='story-inner'>{flow}</div></div>"
        compare_nav = "<a href='#compare'>Compare</a>"
        script = f"<script>\n{COMPARISON_SCRIPT.read_text(encoding='utf-8')}</script>"
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='description' content='An evidence-backed Halo SFT pilot for exact Python output prediction.'>"
        f"<title>{title}</title><link rel='stylesheet' href='style.css'></head><body>"
        "<nav class='page-nav' aria-label='Page sections'><a class='brand' href='#top'>PY / OUTPUT</a>"
        f"<div>{compare_nav}<a href='#results'>Results</a><a href='#method'>Method</a>"
        "<a href='#story-cards'>Story cards</a><a href='#how-to-reproduce'>Reproduce</a></div></nav>"
        f"<header class='hero' id='top'><div class='hero-inner'>{intro}</div></header>"
        f"{workflow}{render_story_cards()}<main id='content'><h2 {chapters}</main>"
        f"<footer>{credits}<a href='#top'>Back to top</a> · Team lead: "
        "<a href='https://github.com/neomatrix369/halo/tree/ft-mistral' target='_blank' "
        "rel='noopener noreferrer'>@neomatrix369</a></footer>"
        f"{SOCIAL_PROFILES.read_text(encoding='utf-8')}{script}</body></html>"
    )


def main(check: bool = False) -> int:
    text = SOURCE.read_text()
    if "HUMAN INTERVENTION" in text:
        raise ValueError("Remove publication placeholders before building the public Space")
    verify_previews()
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "md_in_html"])
    body = body.replace(f'href="{GALLERY_URL}"', 'href="#story-cards"')
    body = re.sub(
        r'<a href="(https?://)',
        r'<a target="_blank" rel="noopener noreferrer" href="\1',
        body,
    )
    page = render_page(text, body)
    if check:
        copies_match = all(
            (OUT.parent / "cards" / filename).is_file()
            and (OUT.parent / "cards" / filename).read_bytes() == (ROOT / "flashcards" / filename).read_bytes()
            for filename, _, _ in CARDS
        )
        if (
            not copies_match
            or not SPACE_SOURCE.is_file()
            or not OUT.is_file()
            or SPACE_SOURCE.read_text() != text
            or OUT.read_text() != page
        ):
            raise ValueError("Space assets are stale: rerun build.py")
        return 0
    SPACE_SOURCE.write_text(text)
    OUT.write_text(page)
    copy_story_cards()
    sys.stderr.write(f"wrote {OUT.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("usage: build.py [--check]")
    sys.exit(main(check="--check" in sys.argv))
