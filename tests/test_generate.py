"""Tests for detector/generate.py: the prompts, resuming generation, checking the texts and the API key."""

import collections
import json
import re

import pytest

from detector.generate import (
    GenerationStopped,
    check_generated,
    generate,
    load_prompts,
    merge_claude,
    read_env_key,
    strip_markdown,
    with_retries,
)

PROMPTS = [
    {"id": "p1", "kind": "essay", "prompt": "a"},
    {"id": "p2", "kind": "essay", "prompt": "b"},
    {"id": "p3", "kind": "review", "prompt": "c"},
    {"id": "p4", "kind": "story", "prompt": "d"},
]


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_prompts_have_the_agreed_mix():
    prompts = load_prompts()
    assert len({p["id"] for p in prompts}) == len(prompts) == 120
    kinds = collections.Counter(p["kind"] for p in prompts)
    assert kinds == {"essay": 60, "review": 12, "news": 12, "explanation": 12, "story": 12, "science": 12}
    assert all(re.search(r"250 to 400 words", p["prompt"]) for p in prompts)
    assert len({p["prompt"] for p in prompts}) == 120


def test_generate_resumes_without_duplicates(tmp_path):
    out = tmp_path / "texts.jsonl"
    calls = []

    def flaky(prompt):
        calls.append(prompt)
        if len(calls) == 3:
            raise RuntimeError("quota exceeded")
        return f"text for {prompt}"

    with pytest.raises(GenerationStopped, match=r"wrote 2; stopped at p3: .*quota exceeded"):
        generate(PROMPTS, flaky, out, model="m", today="2026-12-10")
    assert [r["id"] for r in read_lines(out)] == ["p1", "p2"]

    seen = []
    written = generate(PROMPTS, lambda p: seen.append(p) or f"text for {p}", out, model="m", today="2026-12-10")
    assert written == 2 and seen == ["c", "d"]
    lines = read_lines(out)
    assert [r["id"] for r in lines] == ["p1", "p2", "p3", "p4"]
    assert lines[2] == {"id": "p3", "kind": "review", "model": "m", "date": "2026-12-10", "text": "text for c"}


def test_empty_answer_stops_generation(tmp_path):
    out = tmp_path / "texts.jsonl"
    answers = iter(["fine", "   "])
    with pytest.raises(GenerationStopped, match="p2"):
        generate(PROMPTS, lambda p: next(answers), out, model="m", today="2026-12-10")
    assert [r["id"] for r in read_lines(out)] == ["p1"]


def words(n):
    return " ".join(["word"] * n)


def test_check_generated_finds_each_problem(tmp_path):
    prompts = PROMPTS + [{"id": "p5", "kind": "news", "prompt": "e"}, {"id": "p6", "kind": "news", "prompt": "f"}]
    rows = [
        ("p1", words(200)),
        ("p1", words(200)),
        ("p2", "  "),
        ("p3", words(100)),
        ("p4", words(700)),
        ("p5", "I'm sorry, but I can't help with that. " + words(200)),
    ]
    path = tmp_path / "texts.jsonl"
    path.write_text("".join(
        json.dumps({"id": i, "kind": "k", "model": "m", "date": "d", "text": t}) + "\n" for i, t in rows
    ))
    assert check_generated(path, prompts) == [
        "p1: duplicate",
        "p2: empty",
        "p3: too short (100 words)",
        "p4: too long (700 words)",
        "p5: looks like a refusal",
        "p6: missing",
    ]


def test_check_generated_finds_a_word_count_note(tmp_path):
    path = tmp_path / "texts.jsonl"
    text = words(300) + "\n\n* \n\n**Word Count: 368 words"
    path.write_text(json.dumps({"id": "p1", "kind": "k", "model": "m", "date": "d", "text": text}) + "\n")
    assert check_generated(path, PROMPTS[:1]) == ["p1: has a word-count note"]


def test_check_generated_is_quiet_when_all_is_well(tmp_path):
    path = tmp_path / "texts.jsonl"
    path.write_text(json.dumps({"id": "p1", "kind": "k", "model": "m", "date": "d", "text": words(300)}) + "\n")
    assert check_generated(path, PROMPTS[:1]) == []


def write_batch(batch_dir, replies):
    batch_dir.mkdir(exist_ok=True)
    for rid, text in replies.items():
        (batch_dir / f"{rid}.txt").write_text(text)


def test_merge_claude_adds_fields_keeps_prompt_order_and_removes_batches(tmp_path):
    batches = tmp_path / "claude_batches"
    write_batch(batches, {"p3": "three\n", "p1": "# One\n\nthe **first** reply", "p2": "two"})
    out = tmp_path / "claude.jsonl"
    assert merge_claude(batches, PROMPTS, out, model="claude-x", today="2026-12-10") == 3
    assert [(r["id"], r["kind"], r["model"], r["text"]) for r in read_lines(out)] == [
        ("p1", "essay", "claude-x", "One\n\nthe first reply"),
        ("p2", "essay", "claude-x", "two"),
        ("p3", "review", "claude-x", "three"),
    ]
    assert not list(batches.glob("*.txt"))


def test_merge_claude_refuses_unknown_or_repeated_ids(tmp_path):
    batches = tmp_path / "claude_batches"
    write_batch(batches, {"zz": "?"})
    with pytest.raises(ValueError, match="zz"):
        merge_claude(batches, PROMPTS, tmp_path / "claude.jsonl", model="m", today="d")
    assert (batches / "zz.txt").exists()  # nothing is deleted when the merge fails


@pytest.mark.parametrize(
    "raw, plain",
    [
        ("# Title\n\nSome **bold** and __strong__ text", "Title\n\nSome bold and strong text"),
        ("### A heading\nline", "A heading\nline"),
        ("No #hashtag or 2 * 3 * 4 changes", "No #hashtag or 2 * 3 * 4 changes"),
        ("It is *how* we live, not *why we live*.", "It is how we live, not why we live."),
        ("**Bold** then *italic*, but a*b*c stays", "Bold then italic, but a*b*c stays"),
    ],
)
def test_strip_markdown_removes_heading_bold_and_italic_marks_only(raw, plain):
    assert strip_markdown(raw) == plain


def test_generate_strips_markdown(tmp_path):
    out = tmp_path / "texts.jsonl"
    generate(PROMPTS[:1], lambda p: "## Heading\n**Bold** words", out, model="m", today="d")
    assert read_lines(out)[0]["text"] == "Heading\nBold words"


def test_read_env_key_reads_the_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text('# my keys\nOTHER=1\nGEMINI_API_KEY = "abc123"\n')
    assert read_env_key(path=env) == "abc123"


@pytest.mark.parametrize("content", [None, "OTHER=s3cr3tvalue\n", "GEMINI_API_KEY=\n"])
def test_missing_key_message_has_no_secret(tmp_path, content):
    env = tmp_path / ".env"
    if content is not None:
        env.write_text(content)
    with pytest.raises(SystemExit) as stopped:
        read_env_key(path=env)
    message = str(stopped.value)
    assert "GEMINI_API_KEY" in message and ".env" in message
    assert "s3cr3tvalue" not in message


class FakeAPIError(Exception):
    """Like google.genai's errors: carries the HTTP status code."""

    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


def scripted(*answers):
    """A fake writer that raises or returns each answer in turn."""
    remaining = iter(answers)

    def write(prompt):
        answer = next(remaining)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return write


def test_with_retries_waits_out_a_temporary_overload():
    slept = []
    write = with_retries(scripted(FakeAPIError(503), FakeAPIError(429), "the text"), waits=(30, 60, 120), sleep=slept.append)
    assert write("p") == "the text"
    assert slept == [30, 60]


def test_with_retries_gives_up_after_the_last_wait():
    slept = []
    write = with_retries(scripted(*[FakeAPIError(503)] * 3), waits=(1, 2), sleep=slept.append)
    with pytest.raises(FakeAPIError):
        write("p")
    assert slept == [1, 2]


def test_with_retries_does_not_retry_a_request_that_is_wrong():
    slept = []
    write = with_retries(scripted(FakeAPIError(400)), waits=(1, 2), sleep=slept.append)
    with pytest.raises(FakeAPIError):
        write("p")
    assert slept == []


class ReadTimeout(Exception):
    """Named like httpx's timeout errors, which carry no status code."""


def test_with_retries_treats_a_timeout_as_temporary():
    slept = []
    write = with_retries(scripted(ReadTimeout("no answer in 120 s"), "the text"), waits=(30,), sleep=slept.append)
    assert write("p") == "the text"
    assert slept == [30]
