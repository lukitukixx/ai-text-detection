"""Checks that the README shows the current results and states the caveats a reader needs."""

import json
from pathlib import Path

from detector.site_data import readme_auroc_table, readme_table

README = Path("README.md")
DATA = Path("docs/data.json")


def test_readme_has_the_current_results_table():
    data = json.loads(DATA.read_text())
    assert readme_table(data) in README.read_text()


def test_readme_has_the_current_auroc_table():
    data = json.loads(DATA.read_text())
    assert readme_auroc_table(data) in README.read_text()


def test_readme_states_the_key_caveats():
    text = " ".join(README.read_text().split())  # line breaks do not matter
    assert "must not be used to judge" in text
    assert "rewritten" in text
    assert "MAGE labels them as AI-written" in text
    assert "Claude Code" in text
    assert "free tier" in text
    assert "2304.02819" in text and "2602.05769" in text


def test_readme_figures_exist():
    for figure in ("results_by_test.png", "non_native.png", "strictness.png"):
        assert f"figures/{figure}" in README.read_text()
        assert (Path("figures") / figure).exists(), figure


def test_readme_and_page_describe_the_cleanup_of_the_2026_texts():
    # The replies had their Markdown marks removed, so "unedited" would not be true.
    readme = " ".join(README.read_text().split())
    page = " ".join(Path("docs/index.html").read_text().split())
    for text in (readme, page):
        assert "unedited" not in text
        assert "Markdown" in text
    assert "asked for again" in readme  # the one re-requested Gemini reply
