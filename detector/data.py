"""Load the project's data: MAGE, the Stanford study's essays and our own 2026 texts.

Every loader returns a pandas DataFrame with a `text` column and an `is_ai` column
(1 = written by an AI, 0 = written by a person), so the rest of the code never has to
know how each source stores its labels.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")

# Which MAGE file holds each set we use.
MAGE_FILES = {
    "train": "train.csv",
    "valid": "valid.csv",
    "test": "test.csv",
    "unseen_gpt4": "test_ood_set_gpt.csv",  # GPT-4 texts on topics the training data lacks
    "paraphrased": "test_ood_set_gpt_para.csv",  # the same texts, rewritten sentence by sentence
}

# MAGE's three ways of prompting an AI: continue a text, write on a topic, or follow a detailed request.
PROMPT_TYPES = {"continuation", "topical", "specified"}

# Generators that mean "a person wrote this". Rewritten human texts stay human (design §5).
HUMAN_GENERATORS = {"human", "human_para"}

# For the 2026 test: which MAGE domain holds human texts of the same style as each prompt kind.
STYLE_DOMAINS = {"review": "yelp", "news": "xsum", "explanation": "eli5", "story": "wp", "science": "sci_gen"}

GENERATED_FIELDS = ["id", "kind", "model", "date", "text"]


def parse_src(src: str) -> tuple[str, str]:
    """Split a MAGE source name into (domain, generator).

    MAGE names its sources like "yelp_human", "cmv_machine_continuation_13B",
    "cnn_gpt4", "cnn_human_para" and "cnn_gpt4_para". Domains can contain an
    underscore ("sci_gen"), so we look for the known endings instead of splitting blindly.
    """
    for ending in ("_human_para", "_gpt4_para", "_human", "_gpt4"):
        if src.endswith(ending) and len(src) > len(ending):
            return src[: -len(ending)], ending[1:]
    if "_machine_" in src:
        domain, rest = src.split("_machine_", 1)
        prompt_type, _, generator = rest.partition("_")
        if domain and prompt_type in PROMPT_TYPES and generator:
            return domain, generator
    raise ValueError(f"unknown MAGE source format: {src!r}")


def load_mage(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one MAGE set as columns text, is_ai, domain, generator.

    MAGE's own label is 1 for human and 0 for AI. We work out is_ai from the source
    name instead, and check that the two agree on every text that was not rewritten.
    For the rewritten set we keep only the rewritten texts: MAGE also includes the
    untouched human originals there, which already appear in the unseen-GPT-4 set.
    """
    if name not in MAGE_FILES:
        raise ValueError(f"unknown MAGE set {name!r}; choose from {sorted(MAGE_FILES)}")
    raw = pd.read_csv(
        Path(data_dir) / MAGE_FILES[name],
        encoding="utf-8-sig",
        dtype={"text": str, "src": str, "label": int},
        keep_default_na=False,
    )
    parsed = {src: parse_src(src) for src in raw.src.unique()}
    df = pd.DataFrame(
        {
            "text": raw.text,
            "domain": raw.src.map(lambda s: parsed[s][0]),
            "generator": raw.src.map(lambda s: parsed[s][1]),
        }
    )
    df.insert(1, "is_ai", (~df.generator.isin(HUMAN_GENERATORS)).astype(int))

    rewritten = df.generator.str.endswith("_para")
    disagree = ~rewritten & (df.is_ai != 1 - raw.label)
    if disagree.any():
        bad = raw.src[disagree].iloc[0]
        raise ValueError(f"MAGE label and source disagree for {disagree.sum()} texts, e.g. {bad!r}")

    if name == "paraphrased":
        df = df[rewritten]
    return df.reset_index(drop=True)


def _domain_quotas(available: dict[str, int], n: int) -> dict[str, int]:
    """Share n texts as evenly as possible across domains, never asking a domain for more than it has.

    Domains are taken alphabetically, so any extra text goes to the first ones.
    """
    quotas = dict.fromkeys(available, 0)
    remaining = n
    active = sorted(available)
    while remaining > 0:
        base, extra = divmod(remaining, len(active))
        for i, domain in enumerate(active):
            want = base + (1 if i < extra else 0)
            take = min(want, available[domain] - quotas[domain])
            quotas[domain] += take
            remaining -= take
        active = [d for d in active if quotas[d] < available[d]]
    return quotas


def balanced_sample(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    """Pick n_per_class human texts and n_per_class AI texts, spread over every domain.

    Exact duplicate texts are dropped first, so no text is picked twice. The same seed
    always gives the same rows in the same (shuffled) order.
    """
    df = df.drop_duplicates("text")
    sizes = df.is_ai.value_counts().reindex([0, 1], fill_value=0)
    if sizes.min() < n_per_class:
        raise ValueError(
            f"asked for {n_per_class} texts per class, but there are "
            f"{sizes[0]} human and {sizes[1]} AI texts"
        )
    rng = np.random.default_rng(seed)
    parts = []
    for is_ai in (0, 1):
        group = df[df.is_ai == is_ai]
        quotas = _domain_quotas(group.domain.value_counts().to_dict(), n_per_class)
        for domain in sorted(quotas):
            parts.append(group[group.domain == domain].sample(n=quotas[domain], random_state=rng))
    sample = pd.concat(parts)
    return sample.sample(frac=1, random_state=rng).reset_index(drop=True)


def drop_overlap(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Remove test texts that also appear in the training data (ignoring surrounding spaces)."""
    seen = set(train.text.str.strip())
    return test[~test.text.str.strip().isin(seen)].reset_index(drop=True)


def load_essays(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load the human essays from the Stanford study: 91 TOEFL (non-native) and 88 US 8th-grade."""
    data_dir = Path(data_dir)
    toefl = [e["text"] for e in json.loads((data_dir / "toefl_all_data.json").read_text())
             if e["domain"] == "TOEFL_real_91"]
    us = [e["document"] for e in json.loads((data_dir / "us_8th_grade.json").read_text())]
    return pd.DataFrame(
        {
            "text": toefl + us,
            "group": ["toefl"] * len(toefl) + ["us_8th_grade"] * len(us),
            "is_ai": 0,
        }
    )


def load_generated(path: Path) -> pd.DataFrame:
    """Load our 2026 texts: one JSON object per line with id, kind, model, date and text."""
    records = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        missing = [f for f in GENERATED_FIELDS if f not in record]
        if missing:
            raise ValueError(f"line {number} ({record.get('id', '?')}) is missing {missing}")
        records.append({f: record[f] for f in GENERATED_FIELDS})
    return pd.DataFrame(records, columns=GENERATED_FIELDS)
