"""Author: Halo Competition team
Created: 2026-12-12
Scope: Static Space publication validation and generated-asset freshness.
"""

import hashlib
import importlib.util
import json
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

import pytest

BUILDER = Path(__file__).with_name("build.py")


def seed_previews(root: Path, filenames: Iterable[str]) -> None:
    slides = root / "flashcards"
    cards = root / "cards"
    slides.mkdir()
    cards.mkdir()
    previews = {}
    for filename in filenames:
        slide = slides / filename
        image = cards / f"{slide.stem}.webp"
        slide.write_text("<main>Story</main>")
        image.write_bytes(b"preview")
        previews[filename] = {
            "source": hashlib.sha256(slide.read_bytes()).hexdigest(),
            "image": hashlib.sha256(image.read_bytes()).hexdigest(),
        }
    (cards / "previews.json").write_text(json.dumps(previews))


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("space_build", BUILDER)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    seed_previews(tmp_path, [filename for filename, _, _ in build.CARDS])
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "SOURCE", tmp_path / "source.md")
    monkeypatch.setattr(build, "OUT", tmp_path / "index.html")
    monkeypatch.setattr(build, "SPACE_SOURCE", tmp_path / "WRITEUP.md")
    logos = tmp_path / "logos"
    logos.mkdir()
    for filename, _, _ in build.PLATFORM_CREDITS:
        (logos / f"{filename}.png").touch()
    build.SOURCE.write_text(
        "# Story\n\n<!-- platform-credits -->\n\n## Results\n\n[Evidence](https://example.org/a_(b).md)\n"
    )
    return build


def test_invalid_article_preserves_previous_publication(site: ModuleType) -> None:
    """Scenario: invalid source cannot replace the published Space.

    Slice: static Space publication validation.
    Given a published page and source without a level-two heading,
    When the builder validates the source,
    Then it rejects the source and preserves the published files.
    """
    # ### Given
    site.SPACE_SOURCE.write_text("prior article")
    site.OUT.write_text("prior page")
    site.SOURCE.write_text("# Story without a level-two heading\n")
    # ### When
    with pytest.raises(ValueError, match="level-two heading"):
        site.main()
    # ### Then
    assert (site.SPACE_SOURCE.read_text(), site.OUT.read_text()) == ("prior article", "prior page")


def test_changed_card_blocks_publication_until_preview_is_refreshed(site: ModuleType) -> None:
    """Scenario: a changed canonical card cannot publish with an old preview.

    Slice: static Space asset freshness.
    Given a preview manifest for the current cards,
    When a canonical card changes without refreshing the preview,
    Then publication stops before the existing page is replaced.
    """
    # ### Given
    site.OUT.write_text("prior page")
    (site.ROOT / "flashcards" / "01-start.html").write_text("<main>Changed story</main>")
    # ### When
    with pytest.raises(ValueError, match="Stale preview"):
        site.main()
    # ### Then
    assert site.OUT.read_text() == "prior page"


def test_changed_image_blocks_publication_until_preview_is_refreshed(site: ModuleType) -> None:
    """Scenario: a replaced thumbnail cannot publish with a stale digest.

    Slice: static Space asset freshness.
    Given a preview manifest for the current image,
    When the thumbnail bytes change without refreshing its digest,
    Then publication stops before the existing page is replaced.
    """
    # ### Given
    site.OUT.write_text("prior page")
    (site.OUT.parent / "cards" / "01-start.webp").write_bytes(b"changed image")
    # ### When
    with pytest.raises(ValueError, match="Changed preview"):
        site.main()
    # ### Then
    assert site.OUT.read_text() == "prior page"


def test_check_detects_stale_generated_page(site: ModuleType) -> None:
    """Scenario: check mode reports an out-of-date generated page.

    Slice: static Space generated-asset check.
    Given generated assets matching the source,
    When the generated page is changed by hand,
    Then check mode reports that the Space assets need rebuilding.
    """
    # ### Given
    site.main()
    site.OUT.write_text("old page")
    # ### When
    with pytest.raises(ValueError, match="assets are stale"):
        site.main(check=True)
    # ### Then


@pytest.mark.parametrize("filename", ["WRITEUP.md", "index.html"])
def test_check_reports_missing_generated_file(site: ModuleType, filename: str) -> None:
    site.main()
    (site.OUT.parent / filename).unlink()
    with pytest.raises(ValueError, match="assets are stale"):
        site.main(check=True)


def test_generated_gallery_link_stays_on_the_current_page(site: ModuleType) -> None:
    site.SOURCE.write_text(f"# Story\n\n## Results\n\n[Open the cards]({site.GALLERY_URL})\n")
    site.main()
    assert 'href="#story-cards"' in site.OUT.read_text()


def test_build_preserves_complex_public_link_and_internal_navigation(site: ModuleType) -> None:
    """Scenario: build keeps evidence URLs intact and generates card navigation.

    Slice: static Space rendering.
    Given source with a URL containing parentheses,
    When the Space page is built,
    Then the URL remains intact, opens safely, and the gallery link is present.
    """
    # ### Given
    site.main()
    # ### When
    page = site.OUT.read_text()
    # ### Then
    assert 'href="https://example.org/a_(b).md"' in page
    assert 'target="_blank" rel="noopener noreferrer" href="https://' in page
    assert "href='cards/01-start.html'" in page


def test_build_renders_linked_platform_logos_at_top_and_bottom(site: ModuleType) -> None:
    site.main()
    page = site.OUT.read_text()
    header = page.split("<header ", 1)[1].split("</header>", 1)[0]
    footer = page.split("<footer>", 1)[1].split("</footer>", 1)[0]
    for filename, _, url in site.PLATFORM_CREDITS:
        link = f'<a href="{url}" target="_blank" rel="noopener noreferrer"><img src="logos/{filename}.png"'
        assert header.count(link) == footer.count(link) == 1


def test_missing_platform_logo_preserves_previous_publication(site: ModuleType) -> None:
    site.OUT.write_text("prior page")
    (site.OUT.parent / "logos" / "modal.png").unlink()
    with pytest.raises(ValueError, match="Missing platform logo: logos/modal.png"):
        site.main()
    assert site.OUT.read_text() == "prior page"


def test_build_renders_markdown_table_inside_collapsed_details(site: ModuleType) -> None:
    site.SOURCE.write_text(
        '# Story\n\n## Results\n\n<details class="writeup-details" markdown="1">\n'
        "<summary>Compare experiments</summary>\n\n"
        "| Version | Score |\n| --- | --- |\n| v0.4.1 | 5/8 |\n\n</details>\n"
    )
    site.main()
    page = site.OUT.read_text()
    details = page.split('<details class="writeup-details">', 1)[1].split("</details>", 1)[0]
    assert "<summary>Compare experiments</summary>" in details
    assert "<td>5/8</td>" in details


def test_interactive_hero_uses_frozen_regression_results(site: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(site, "ROOT", BUILDER.parents[2])
    hero = site.render_hero()
    _, payload = hero.split('id="regression-cases">', 1)
    cases = json.loads(payload.split("</script>", 1)[0])
    assert len(cases) == 8
    assert sum(row["base"] for row in cases) == 0
    assert sum(row["adapter"] for row in cases) == 5
    assert hero.count('data-case="') == 8
    assert '<strong id="lab-count">5/8</strong>' in hero


def test_interactive_hero_escapes_code_in_script_data(site: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    program = 'print("</script>")'
    cases = [{"name": "Literal", "base": False, "adapter": True, "code": program, "answer": "</script>"}]
    monkeypatch.setattr(site, "load_regression_cases", lambda: cases)
    hero = site.render_hero()
    _, payload = hero.split('id="regression-cases">', 1)
    data, remainder = payload.split("</script>", 1)
    assert json.loads(data) == cases
    assert "</script>" not in remainder
