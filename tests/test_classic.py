"""Tests for the classic detector (detector/classic.py) and its JavaScript twin (docs/classic.js)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from detector.classic import export_json, scores, top_terms, train_classic

NODE_SCRIPT = Path("tests/js/score_fixtures.mjs")


def toy_model(**kwargs):
    """A model that can only learn one thing: "delve tapestry" means AI, "lol tbh" means human."""
    ai = [f"the essay will delve into the rich tapestry of idea number {i}" for i in range(20)]
    human = [f"lol tbh this was fine i guess number {i}" for i in range(20)]
    return train_classic(ai + human, [1] * 20 + [0] * 20, **kwargs)


def run_node(*args):
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is needed to test the page's copy of the classic model")
    result = subprocess.run([node, str(NODE_SCRIPT), *map(str, args)], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_toy_model_learns_the_obvious_split():
    model = toy_model()
    ai_like, human_like = scores(model, ["we delve deeper", "lol ok"])
    assert ai_like > 0.5 > human_like


def test_top_terms_point_the_right_way():
    terms = top_terms(toy_model(), "we delve deeper and lol")
    assert terms[0][0] in {"delve", "lol"}
    weights = dict(terms)
    assert weights["delve"] > 0 > weights["lol"]


def test_export_respects_the_vocabulary_cap_and_is_strict_json():
    exported = export_json(toy_model(max_features=5))
    assert len(exported["terms"]) == len(exported["idf"]) == len(exported["coef"]) == 5
    json.dumps(exported, allow_nan=False)  # raises if any value is NaN or infinite


FIXTURES = [
    "The essay will delve into the tapestry of ideas, lol, and then it ends.",
    "",
    "?!...",
    "Café naïve résumé delve",
    "İstanbul and the KELVIN sign K, tbh",
    "delve " * 1000,
    "snake_case and digits 2026 tapestry_2",
    "tabs\tand\nnew lines\r\nlol\ttbh",
]


def test_js_matches_python(tmp_path):
    model = toy_model()
    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(export_json(model)))
    fixtures_path = tmp_path / "fixtures.json"
    fixtures_path.write_text(json.dumps(FIXTURES))

    js = run_node("score", model_path, fixtures_path)
    python = scores(model, FIXTURES)
    for text, from_js, from_python in zip(FIXTURES, js, python):
        assert from_js["probability"] == pytest.approx(from_python, abs=1e-4), text

    js_terms = [(t["term"], t["weight"]) for t in js[0]["terms"]]
    py_terms = top_terms(model, FIXTURES[0], k=len(js_terms))
    assert [t for t, _ in js_terms] == [t for t, _ in py_terms]
    assert [w for _, w in js_terms] == pytest.approx([w for _, w in py_terms], abs=1e-4)


def test_word_count_and_minimum():
    result = run_node("words", "one two  three\nfour")
    assert result == {"count": 4, "minimum": 50}
