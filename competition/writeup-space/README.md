---
title: Python Output, Precisely
emoji: 🐍
colorFrom: blue
colorTo: blue
sdk: static
pinned: false
---

Writeup for the White Circle Halo Competition, track `ft-mistral`. Team lead: @neomatrix369.

Regular rebuild, from the repository root, render `index.html` from `competition/WRITEUP.md` and copy the four canonical `flashcards/*.html` slides into `cards/`:

```bash
uv run --no-project --python 3.12 --with markdown \
  python competition/writeup-space/build.py
```

After changing a slide, refresh its image preview (maintenance; requires local Playwright, Chromium and Pillow):

```bash
python3 competition/writeup-space/render_previews.py
```

The Space serves `index.html`, styled by `style.css`, and a four-card visual gallery. The generated [Markdown source](WRITEUP.md) is included for readers who prefer text. The project manifest's `writeup` field points to this Space. Repository evidence links target the public fork's `ft-mistral` branch and open outside the Space iframe.
