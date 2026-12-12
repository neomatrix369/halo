"""Render flashcard preview images from the canonical offline HTML slides."""

from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "flashcards"
DESTINATION = Path(__file__).resolve().parent / "cards"


def main() -> None:
    DESTINATION.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        for slide in sorted(SOURCE.glob("[0-9][0-9]-*.html")):
            page.goto(slide.as_uri(), wait_until="load")
            image = Image.open(BytesIO(page.screenshot()))
            image.resize((960, 540)).save(DESTINATION / f"{slide.stem}.webp", "WEBP", quality=85)
        browser.close()


if __name__ == "__main__":
    main()
