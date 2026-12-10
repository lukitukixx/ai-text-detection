"""Tests for detector/site_data.py: the numbers the web page and the README show."""

import json
from pathlib import Path

import pytest

from detector.evaluate import HEADLINE, STEPS, Counts
from detector.site_data import DETECTORS, TESTS, build, readme_auroc_table, readme_table, write

DATA_PATH = Path("docs/data.json")
TEST_IDS = [test_id for test_id, _ in TESTS]


def fake_generated(tmp_path):
    for name, text in (("claude", "A Claude essay about bikes."), ("gemini", "A Gemini story about a dragon.")):
        record = {"id": "essay-01", "kind": "essay", "model": name, "date": "2026-12-10", "text": text}
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(record) + "\n")
    return [
        {"model": "claude", "kind": "essay", "text": "A Claude essay about bikes."},
        {"model": "gemini", "kind": "story", "text": "A Gemini story about a dragon."},
    ]


def counts_for(test_id):
    if test_id in ("claude_2026", "gemini_2026"):
        return Counts(ai_caught=90, ai_total=120, human_flagged=0, human_total=0)  # no human texts in these tests
    return Counts(ai_caught=970, ai_total=1000, human_flagged=10, human_total=1000)


def sample_data(tmp_path, examples=None):
    detectors = [d for d, _ in DETECTORS]
    counts = {d: {step: {t: counts_for(t) for t in TEST_IDS} for step in STEPS} for d in detectors}
    aurocs = {d: {t: 0.95 for t in TEST_IDS} for d in detectors}
    essays = {
        d: {step: {"toefl": Counts(0, 0, 9, 91), "us_8th_grade": Counts(0, 0, 1, 88)} for step in STEPS} for d in detectors
    }
    meta = {"n_per_class": 15000, "training": {"human": 15000, "ai": 15000}}
    return build(counts, aurocs, essays, meta, examples or fake_generated(tmp_path), generated_dir=tmp_path)


def test_build_is_strict_json_and_small(tmp_path):
    text = json.dumps(sample_data(tmp_path), allow_nan=False, separators=(",", ":"))
    assert len(text.encode()) < 100_000


def test_results_carry_counts_and_margins(tmp_path):
    lab = sample_data(tmp_path)["results"]["classic"][str(HEADLINE)]["lab"]
    assert (lab["ai_caught"], lab["ai_total"], lab["human_flagged"], lab["human_total"]) == (970, 1000, 10, 1000)
    # Wilson 95% interval for 10 of 1000, worked out by hand: 0.54% to 1.83%.
    assert (lab["human_low"], lab["human_high"]) == pytest.approx((0.0054, 0.0183), abs=1e-4)


def test_not_applicable_is_none_for_2026_humans(tmp_path):
    for test_id in ("claude_2026", "gemini_2026"):
        entry = sample_data(tmp_path)["results"]["transformer"][str(HEADLINE)][test_id]
        assert entry["human_flagged"] is entry["human_total"] is entry["human_low"] is entry["human_high"] is None
        assert entry["ai_caught"] == 90


def test_essays_give_the_share_flagged_in_each_group(tmp_path):
    toefl = sample_data(tmp_path)["essays"]["classic"][str(HEADLINE)]["toefl"]
    assert (toefl["flagged"], toefl["total"]) == (9, 91)
    assert toefl["low"] < 9 / 91 < toefl["high"]


def test_examples_only_come_from_our_generated_texts(tmp_path):
    examples = fake_generated(tmp_path)
    assert [e["text"] for e in sample_data(tmp_path, examples)["examples"]] == [e["text"] for e in examples]
    sneaky = [*examples[:1], {"model": "gemini", "kind": "story", "text": "A text from somewhere else."}]
    with pytest.raises(ValueError, match="not one of our generated texts"):
        sample_data(tmp_path, sneaky)


def test_data_has_every_step_and_test(tmp_path):
    data = sample_data(tmp_path)
    assert data["meta"]["steps"] == list(STEPS) and data["meta"]["headline"] == HEADLINE
    assert [t["id"] for t in data["tests"]] == TEST_IDS
    for detector, _ in DETECTORS:
        assert set(data["results"][detector]) == {str(s) for s in STEPS}
        assert all(set(by_test) == set(TEST_IDS) for by_test in data["results"][detector].values())
        assert set(data["auroc"][detector]) == set(TEST_IDS)


def test_write_is_compact_and_round_trips(tmp_path):
    data = sample_data(tmp_path)
    path = tmp_path / "data.json"
    write(data, path)
    assert json.loads(path.read_text()) == data
    assert ": " not in path.read_text()[:200]  # compact separators


def test_readme_table_shows_both_detectors_and_na(tmp_path):
    table = readme_table(sample_data(tmp_path))
    assert "| Lab | 97.0% | 1.0% | 97.0% | 1.0% |" in table
    assert "| Claude (2026) | 75.0% | n/a | 75.0% | n/a |" in table
    assert "| Non-native essays (TOEFL), wrongly flagged | n/a | 9.9% | n/a | 9.9% |" in table


def test_readme_auroc_table_has_one_row_per_test(tmp_path):
    data = sample_data(tmp_path)
    data["auroc"]["classic"]["lab"] = 0.9876
    data["auroc"]["transformer"]["lab"] = 0.5
    lines = readme_auroc_table(data).splitlines()
    assert lines[0] == "| Test | Classic (word counts) | Transformer (ELECTRA-small) |"
    assert "| Lab | 0.99 | 0.50 |" in lines
    assert "| Claude (2026) | 0.95 | 0.95 |" in lines
    assert len(lines) == 2 + len(TESTS)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="docs/data.json is written by analysis.ipynb")
def test_committed_data_matches_the_notebook_run():
    data = json.loads(DATA_PATH.read_text())
    n = data["meta"]["n_per_class"]
    assert data["meta"]["training"] == {"human": n, "ai": n}
    for detector, _ in DETECTORS:
        assert data["results"][detector][str(HEADLINE)]["lab"]["human_total"] > 0
