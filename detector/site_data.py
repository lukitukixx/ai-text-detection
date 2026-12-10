"""Package the results for the web page (docs/data.json) and the README table.

Only numbers leave this module: counts, shares, margins of error and AUROC. The two example
texts shown on the page must be ones the AIs wrote for this project (data_generated/), never
texts from MAGE or the Stanford study, which we are not allowed to republish.
"""

import json
from pathlib import Path

from detector.evaluate import HEADLINE, STEPS, Counts, wilson
from detector.generate import GENERATED_DIR

DETECTORS = [("classic", "Classic (word counts)"), ("transformer", "Transformer (ELECTRA-small)")]
TESTS = [
    ("lab", "Lab"),
    ("unseen_2023", "Unseen AI (GPT-4, 2023)"),
    ("claude_2026", "Claude (2026)"),
    ("gemini_2026", "Gemini (2026)"),
    ("rewritten", "Rewritten by AI"),
]
ESSAY_GROUPS = [("toefl", "Non-native essays (TOEFL)"), ("us_8th_grade", "US 8th-grade essays")]
MIN_WORDS = 50  # the page refuses to judge shorter texts (docs/classic.js has the same number)


def _share(k: int, n: int) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    low, high = wilson(k, n)
    return round(low, 4), round(high, 4)


def _result(c: Counts) -> dict:
    ai_low, ai_high = _share(c.ai_caught, c.ai_total)
    human_low, human_high = _share(c.human_flagged, c.human_total)
    return {
        "ai_caught": c.ai_caught if c.ai_total else None,
        "ai_total": c.ai_total or None,
        "human_flagged": c.human_flagged if c.human_total else None,  # None: no human texts in this test
        "human_total": c.human_total or None,
        "ai_low": ai_low,
        "ai_high": ai_high,
        "human_low": human_low,
        "human_high": human_high,
    }


def _essay(c: Counts) -> dict:
    low, high = _share(c.human_flagged, c.human_total)
    return {"flagged": c.human_flagged, "total": c.human_total, "low": low, "high": high}


def _check_examples(examples, generated_dir: Path) -> None:
    ours = set()
    for path in Path(generated_dir).glob("*.jsonl"):
        ours |= {json.loads(line)["text"] for line in path.read_text().splitlines() if line.strip()}
    for example in examples:
        if example["text"] not in ours:
            raise ValueError(f"example from {example['model']} is not one of our generated texts")


def build(counts, aurocs, essays, meta, examples, generated_dir: Path = GENERATED_DIR) -> dict:
    """Assemble everything the page shows.

    counts[detector][step][test_id] and essays[detector][step][group] are Counts;
    aurocs[detector][test_id] is a float; meta is passed through, plus the steps,
    the headline step and the minimum length the page needs.
    """
    _check_examples(examples, generated_dir)
    return {
        "meta": {**meta, "steps": list(STEPS), "headline": HEADLINE, "min_words": MIN_WORDS},
        "tests": [{"id": test_id, "label": label} for test_id, label in TESTS],
        "detectors": [{"id": d, "label": label} for d, label in DETECTORS],
        "results": {
            d: {str(step): {t: _result(counts[d][step][t]) for t, _ in TESTS} for step in STEPS} for d, _ in DETECTORS
        },
        "auroc": {d: {t: round(float(aurocs[d][t]), 4) for t, _ in TESTS} for d, _ in DETECTORS},
        "essays": {
            d: {str(step): {g: _essay(essays[d][step][g]) for g, _ in ESSAY_GROUPS} for step in STEPS}
            for d, _ in DETECTORS
        },
        "examples": [{"model": e["model"], "kind": e["kind"], "text": e["text"]} for e in examples],
    }


def write(data: dict, path: Path = Path("docs/data.json")) -> None:
    """Save as strict, compact JSON (no NaN or Infinity, no extra spaces)."""
    Path(path).write_text(json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False) + "\n")


def _pct(k, n) -> str:
    return "n/a" if not n else f"{100 * k / n:.1f}%"


def readme_table(data: dict) -> str:
    """The README's results table at the headline strictness (1 in 100 human texts wrongly flagged)."""
    step = str(data["meta"]["headline"])
    names = [d["label"] for d in data["detectors"]]
    lines = [
        "| Test | " + " | ".join(f"{n}: AI caught | {n}: humans wrongly flagged" for n in names) + " |",
        "|---" * (1 + 2 * len(names)) + "|",
    ]
    for test in data["tests"]:
        cells = []
        for d in data["detectors"]:
            r = data["results"][d["id"]][step][test["id"]]
            cells += [_pct(r["ai_caught"], r["ai_total"]), _pct(r["human_flagged"], r["human_total"])]
        lines.append(f"| {test['label']} | " + " | ".join(cells) + " |")
    for group, label in ESSAY_GROUPS:
        cells = []
        for d in data["detectors"]:
            e = data["essays"][d["id"]][step][group]
            cells += ["n/a", _pct(e["flagged"], e["total"])]  # essays hold no AI texts
        lines.append(f"| {label}, wrongly flagged | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readme_auroc_table(data: dict) -> str:
    """The README's AUROC table: how well each detector separates human from AI text in each test,
    at any strictness (1 is perfect, 0.5 is a coin flip)."""
    names = [d["label"] for d in data["detectors"]]
    lines = ["| Test | " + " | ".join(names) + " |", "|---" * (1 + len(names)) + "|"]
    for test in data["tests"]:
        cells = [f"{data['auroc'][d['id']][test['id']]:.2f}" for d in data["detectors"]]
        lines.append(f"| {test['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
