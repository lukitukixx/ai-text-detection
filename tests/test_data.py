"""Tests for detector/data.py: reading MAGE, the essays and our generated texts."""

import json

import pandas as pd
import pytest

from detector.data import (
    balanced_sample,
    drop_overlap,
    load_essays,
    load_generated,
    load_mage,
    parse_src,
)


def write_mage_csv(path, rows):
    """Write rows of (text, label, src) with MAGE's real header, which starts with a byte-order mark."""
    pd.DataFrame(rows, columns=["text", "label", "src"]).to_csv(path, index=False, encoding="utf-8-sig")


@pytest.mark.parametrize(
    "src, expected",
    [
        ("sci_gen_human", ("sci_gen", "human")),
        ("cmv_machine_continuation_13B", ("cmv", "13B")),
        ("yelp_machine_continuation_text-davinci-003", ("yelp", "text-davinci-003")),
        ("sci_gen_machine_topical_bloom_7b", ("sci_gen", "bloom_7b")),
        ("cnn_gpt4", ("cnn", "gpt4")),
        ("cnn_human_para", ("cnn", "human_para")),
        ("cnn_gpt4_para", ("cnn", "gpt4_para")),
    ],
)
def test_parse_src(src, expected):
    assert parse_src(src) == expected


@pytest.mark.parametrize("src", ["mystery", "cnn_machine_unknowntype_7B", "_human"])
def test_parse_src_rejects_unknown_formats(src):
    with pytest.raises(ValueError, match=src):
        parse_src(src)


def test_load_mage_turns_labels_and_sources_into_columns(tmp_path):
    write_mage_csv(
        tmp_path / "valid.csv",
        [("a person wrote this", 1, "yelp_human"), ("a model wrote this", 0, "sci_gen_machine_topical_7B")],
    )
    df = load_mage("valid", tmp_path)
    assert list(df.columns) == ["text", "is_ai", "domain", "generator"]
    assert df.is_ai.tolist() == [0, 1]
    assert df.domain.tolist() == ["yelp", "sci_gen"]
    assert df.generator.tolist() == ["human", "7B"]


def test_rewritten_human_texts_stay_human(tmp_path):
    write_mage_csv(
        tmp_path / "test_ood_set_gpt_para.csv",
        [
            ("a person's text, rewritten by an AI", 0, "cnn_human_para"),
            ("an AI's text, rewritten by an AI", 0, "cnn_gpt4_para"),
            ("the person's original text", 1, "cnn_human"),
        ],
    )
    df = load_mage("paraphrased", tmp_path)
    assert df.set_index("generator").is_ai.to_dict() == {"human_para": 0, "gpt4_para": 1}


def test_label_and_src_must_agree(tmp_path):
    write_mage_csv(tmp_path / "valid.csv", [("text", 0, "yelp_human")])
    with pytest.raises(ValueError, match="yelp_human"):
        load_mage("valid", tmp_path)


def test_load_mage_rejects_unknown_names(tmp_path):
    with pytest.raises(ValueError, match="nonsense"):
        load_mage("nonsense", tmp_path)


def make_pool():
    """Humans in domains a and b (10 each); AIs in a (10), b (only 2) and c (10)."""
    rows = []
    for is_ai, domain, n in [(0, "a", 10), (0, "b", 10), (1, "a", 10), (1, "b", 2), (1, "c", 10)]:
        rows += [(f"{is_ai}-{domain}-{i}", is_ai, domain, "g") for i in range(n)]
    return pd.DataFrame(rows, columns=["text", "is_ai", "domain", "generator"])


def test_balanced_sample_spreads_each_class_over_its_domains():
    sample = balanced_sample(make_pool(), n_per_class=9, seed=0)
    counts = sample.groupby(["is_ai", "domain"]).size().to_dict()
    # Humans: 9 over a and b -> 5 and 4 (the extra goes to the first domain alphabetically).
    # AIs: 3 each over a, b, c, but b has only 2, so its missing one goes to a: 4, 2, 3.
    assert counts == {(0, "a"): 5, (0, "b"): 4, (1, "a"): 4, (1, "b"): 2, (1, "c"): 3}
    assert sample.text.is_unique


def test_balanced_sample_repeats_with_the_same_seed():
    first = balanced_sample(make_pool(), n_per_class=6, seed=1)
    again = balanced_sample(make_pool(), n_per_class=6, seed=1)
    other = balanced_sample(make_pool(), n_per_class=6, seed=2)
    assert first.text.tolist() == again.text.tolist()
    assert sorted(first.text) != sorted(other.text)


def test_balanced_sample_refuses_more_than_a_class_has():
    with pytest.raises(ValueError, match="22"):
        balanced_sample(make_pool(), n_per_class=23, seed=0)


def test_drop_overlap_removes_texts_seen_in_training():
    test = pd.DataFrame({"text": ["  same text \n", "new text"], "is_ai": [0, 1]})
    train = pd.DataFrame({"text": ["same text"], "is_ai": [0]})
    kept = drop_overlap(test, train)
    assert kept.text.tolist() == ["new text"]
    assert kept.index.tolist() == [0]


def test_load_essays_reads_both_groups(tmp_path):
    hf_entries = [
        {"text": "toefl essay", "domain": "TOEFL_real_91", "name": "Real TOEFL", "kind": "Human-Written", "model": "Human"},
        {"text": "polished", "domain": "TOEFL_gpt4polished_91", "name": "x", "kind": "AI-Generated", "model": "GPT4"},
        {"text": "college", "domain": "CollegeEssay_real_70", "name": "x", "kind": "Human-Written", "model": "Human"},
    ]
    (tmp_path / "toefl_all_data.json").write_text(json.dumps(hf_entries))
    (tmp_path / "us_8th_grade.json").write_text(json.dumps([{"document": "us one"}, {"document": "us two"}]))
    df = load_essays(tmp_path)
    assert df.to_dict("records") == [
        {"text": "toefl essay", "group": "toefl", "is_ai": 0},
        {"text": "us one", "group": "us_8th_grade", "is_ai": 0},
        {"text": "us two", "group": "us_8th_grade", "is_ai": 0},
    ]


def test_load_generated_reads_lines_and_rejects_missing_fields(tmp_path):
    good = {"id": "essay-01", "kind": "essay", "model": "m", "date": "2026-12-10", "text": "hello"}
    path = tmp_path / "texts.jsonl"
    path.write_text(json.dumps(good) + "\n")
    assert load_generated(path).to_dict("records") == [good]

    path.write_text(json.dumps({"id": "essay-02", "text": "no kind"}) + "\n")
    with pytest.raises(ValueError, match="essay-02"):
        load_generated(path)
