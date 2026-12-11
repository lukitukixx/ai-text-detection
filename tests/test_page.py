"""Checks on the interactive page (docs/) that do not need a browser.

The browser checks (charts drawing, the demo matching Python, no request carrying the typed text)
are done by hand in the preview; these pin what the HTML and scripts promise.
"""

import re
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path("docs")
PAGE = DOCS / "index.html"
CHART_JS = "https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"
TRANSFORMERS_JS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2"


class _Collector(HTMLParser):
    """Records the text inside elements with an id or a data-* attribute, and every src/href."""

    def __init__(self):
        super().__init__()
        self.open = []
        self.text = {}
        self.scripts = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script" and "src" in attrs:
            self.scripts.append(attrs["src"])
        if tag == "link" and "href" in attrs:
            self.links.append(attrs["href"])
        keys = [f"#{attrs['id']}"] if "id" in attrs else []
        keys += [f"[{name}]" for name in attrs if name.startswith("data-")]
        self.open.append((tag, keys))
        for key in keys:
            self.text.setdefault(key, []).append("")

    def handle_endtag(self, tag):
        while self.open:
            open_tag, _ = self.open.pop()
            if open_tag == tag:
                break

    def handle_data(self, data):
        for _, keys in self.open:
            for key in keys:
                self.text[key][-1] += data


def _page():
    collector = _Collector()
    collector.feed(PAGE.read_text())
    return collector


def _section(page, name):
    return " ".join(page.text.get(f"#{name}", [""]))


def test_the_sections_exist():
    page = _page()
    for name in ("try-it", "results", "non-native", "strictness", "limitations"):
        assert page.text.get(f"#{name}"), name


def test_the_warning_and_the_privacy_promise_are_on_the_page():
    page = _page()
    warning = _section(page, "not-for-judging")
    assert "must not be used to judge" in warning
    assert "never leaves your browser" in _section(page, "try-it")


def test_scripts_are_the_two_pinned_libraries_and_local_files():
    page = _page()
    external = [s for s in page.scripts if s.startswith("http")]
    assert external == [CHART_JS]
    assert all(not s.startswith("http") for s in page.scripts if s != CHART_JS)
    app = (DOCS / "app.js").read_text()
    assert TRANSFORMERS_JS in app
    assert "allowRemoteModels = false" in app


def test_nothing_else_is_loaded_from_other_hosts_and_there_is_no_analytics():
    html = PAGE.read_text()
    code = html + (DOCS / "app.js").read_text() + (DOCS / "classic.js").read_text()
    loaded = re.findall(r"""(?:src=|import\(|fetch\()\s*["'`](https?://[^"'`]+)""", code)
    assert set(loaded) <= {CHART_JS, TRANSFORMERS_JS}, loaded
    page = _page()
    assert all(not href.startswith("http") or href.startswith("https://lukitukixx.github.io/") for href in page.links)
    for word in ("gtag", "google-analytics", "googletagmanager", "plausible", "umami", "matomo", "sendBeacon"):
        assert word not in code, word


def test_hint_spans_have_default_text():
    page = _page()
    keys = [k for k in page.text if k.startswith("[data-")]
    assert keys
    for key in keys:
        assert all(text.strip() for text in page.text[key]), key


def test_the_page_says_what_the_detectors_cannot_do():
    text = _section(_page(), "try-it")
    assert "first 256 tokens" in text
    assert "trained on English" in text


def test_the_transformer_is_never_served_stale():
    # Transformers.js's own cache keeps a model file forever under its address, so after an update
    # returning visitors would score with the old model. Off, the ordinary HTTP cache asks the site.
    assert "useBrowserCache = false" in (DOCS / "app.js").read_text()


def test_the_chart_library_never_holds_up_the_demo():
    # A deferred Chart.js runs before app.js (a module), so a slow CDN left Check dead until it
    # loaded; loaded async, it can arrive whenever it likes.
    tag = re.search(r"<script[^>]*" + re.escape(CHART_JS) + r"[^>]*>", PAGE.read_text()).group(0)
    assert " async" in tag and " defer" not in tag


def test_outside_finding_reports_the_human_texts_wrongly_flagged_too():
    # "caught 14% to 69% of AI texts" reads as success unless the false flags sit beside it.
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    data = json.loads((DOCS / "data.json").read_text())
    run = subprocess.run([node, "tests/js/findings.mjs", str(DOCS / "data.json")], capture_output=True, text=True, check=True)
    outside = json.loads(run.stdout)["outside"]
    key = str(data["meta"]["headline"])

    def worst(detector):
        rates = [100 * r["human_flagged"] / r["human_total"]
                 for test, r in data["results"][detector][key].items() if test != "lab" and r["human_total"]]
        x = max(rates)
        return f"{x:.{1 if x < 10 else 0}f}%"

    assert f"wrongly flagging up to {worst('classic')} and {worst('transformer')} of human texts" in outside


def test_the_page_cites_both_sides_of_the_non_native_question():
    html = PAGE.read_text()
    assert "2304.02819" in html and "2602.05769" in html
