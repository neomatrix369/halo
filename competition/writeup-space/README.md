---
title: Python Output, Precisely
emoji: 🐍
colorFrom: blue
colorTo: blue
sdk: static
pinned: false
---

Writeup for the [White Circle Halo Competition](https://whitecircle.com/halo), track `ft-mistral`. Team lead: [@neomatrix369](https://github.com/neomatrix369/halo/tree/ft-mistral).

The canonical write-up and four offline slides live in the repository, not in this generated Space package. The preview manifest records the SHA-256 of each slide and image so a build cannot silently pair a new card with an old thumbnail.

```mermaid
flowchart LR
    writeup["1. competition/WRITEUP.md"] --> build["3. build.py validates and renders"]
    slides["1. flashcards/*.html"] --> preview["2. render_previews.py"]
    slides --> build
    preview --> images["2. cards/*.webp + previews.json"]
    images --> build
    build --> assets["4. index.html + WRITEUP.md + cards/*.html"]
    assets --> space["5. Public static Hugging Face Space"]
    images --> space
```

After a slide changes, refresh its previews (maintenance; local Chromium required). Install the pinned browser once, then render the previews from the repository root:

```bash
uv run --no-project --python 3.12 --with playwright==1.65.3 --with pillow==13.0.0 \
  python -m playwright install chromium
uv run --no-project --python 3.12 --with playwright==1.65.3 --with pillow==13.0.0 \
  python competition/writeup-space/render_previews.py
```

A regular rebuild renders the write-up and regression comparison, inlines `comparison.js` and `social-profiles.html`, and copies the four canonical slides. The comparison uses the frozen regression programs and the recorded model verdicts. Run the builder from the repository root. It refuses missing or stale previews:

```bash
uv run --no-project --python 3.12 --with markdown==3.11.4 \
  python competition/writeup-space/build.py
```

Before publication, run the same command with `--check` (maintenance) to detect stale generated HTML, Markdown, card copies, or thumbnails. It does not write files. The focused builder tests exercise stale-asset detection and validation before output writes:

```bash
uv run --no-project --python 3.12 --with markdown==3.11.4 \
  python competition/writeup-space/build.py --check
uv run --no-project --python 3.12 --with markdown==3.11.4 --with pytest==9.0.3 \
  python -m pytest -q competition/writeup-space/test_build.py
```

## Publish and verify

After reviewing the generated diff, upload this directory's `README.md`, `index.html`, `style.css`, `WRITEUP.md`, all files under `cards/` and `logos/`, and the `.review-shots/*.png` images to the existing `neomatrix369/python-output-precisely` Space repository. The README links to those captures. Do not upload the generator scripts; they read canonical sources outside the Space. Commit and push the Space repository only with the owner's authorization.

Open the [Space](https://huggingface.co/spaces/neomatrix369/python-output-precisely) without signing in. Confirm its new revision is running; inspect the page and all four cards at desktop and phone widths. Check that `style.css`, the card thumbnails, and the platform logos at the top and bottom load, the cards return to the write-up, and public evidence links open outside the Space iframe. The live HTML may include Hugging Face-injected metadata; compare the rendered page, not its raw bytes, with the local file.

The Space serves `index.html`, styled by `style.css`, and a four-card visual gallery. The generated [Markdown source](WRITEUP.md) is included for readers who prefer text. The project manifest's `writeup` field points to this Space. Repository evidence links target the public fork's `ft-mistral` branch and open outside the Space iframe.

## Review captures

Desktop and phone screenshots of the locally generated page and each card are in [`.review-shots/`](.review-shots/): [index](.review-shots/index-1280.png) · [start](.review-shots/01-start-1280.png) · [pivot](.review-shots/02-pivot-1280.png) · [milestones](.review-shots/03-milestones-1280.png) · [current state](.review-shots/04-current-state-1280.png). Each capture also has a 390 px phone version; verify the live Space separately after publication.
