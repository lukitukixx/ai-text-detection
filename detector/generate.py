"""Make and check the 2026 test texts: the same 120 prompts answered by Claude and by Gemini.

These texts are only ever used to *test* the detectors, never to train them.

Command line (run from the project folder):
    uv run python -m detector.generate models                 list the Gemini Flash models your key can use
    uv run python -m detector.generate gemini --model NAME    write data_generated/gemini.jsonl (resumes if stopped)
    uv run python -m detector.generate merge-claude --model claude-sonnet-5-5
                                                              merge the Claude replies into claude.jsonl
    uv run python -m detector.generate check                  report any problem in both files
"""

import argparse
import datetime
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

PROMPTS_PATH = Path("prompts/prompts.json")
GENERATED_DIR = Path("data_generated")
CLAUDE_BATCH_DIR = GENERATED_DIR / "claude_batches"  # one <prompt id>.txt per reply, written by the subagents
CLAUDE_PATH = GENERATED_DIR / "claude.jsonl"
GEMINI_PATH = GENERATED_DIR / "gemini.jsonl"

SECONDS_BETWEEN_CALLS = 7  # stays under the free tier's per-minute limit
RETRY_WAITS = (30, 60, 120, 240)  # seconds to wait before each retry of a call that failed for a moment
TEMPORARY_ERRORS = {429, 500, 502, 503, 504}  # "too many requests" and "server busy" HTTP codes
SECONDS_PER_CALL = 120  # give up on a call that has not answered by then (it is retried)
MIN_WORDS, MAX_WORDS = 150, 600  # the prompts ask for 250 to 400; this leaves room either side
REFUSAL_STARTS = ("i can't", "i cannot", "i'm sorry", "i am sorry", "as an ai")
_WORD_COUNT_NOTE = re.compile(r"^\W*word count\b", re.IGNORECASE | re.MULTILINE)  # e.g. "**Word Count: 368 words"


# Both AIs format replies in Markdown. Removing heading, bold and italic marks gives the text a
# person would get by pasting the reply into a document, and treats both AIs the same way.
_HEADING = re.compile(r"^#{1,6}[ \t]+", re.MULTILINE)
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_ITALIC = re.compile(r"(?<![*\w])\*(?=[^\s*])([^*\n]+?)(?<=\S)\*(?![*\w])")  # *word*, not 2 * 3 or a*b


def strip_markdown(text: str) -> str:
    """Remove Markdown heading marks (# at the start of a line), bold (** or __) and italic (*) marks."""
    return _ITALIC.sub(r"\1", _BOLD.sub(r"\2", _HEADING.sub("", text)))


class GenerationStopped(Exception):
    """Raised when generation stops early; what was written so far is kept, so a rerun resumes."""


def load_prompts(path: Path = PROMPTS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip()}


def generate(prompts, write_text: Callable[[str], str], out_path: Path, model: str, today: str) -> int:
    """Answer every prompt not yet in out_path, appending one JSON line per answer.

    Stops at the first error or empty answer (for example when the free tier's daily quota
    runs out) and says how far it got; running it again carries on from there.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out_path)
    written = 0
    for p in prompts:
        if p["id"] in done:
            continue
        try:
            text = write_text(p["prompt"])
        except Exception as error:  # any failure: keep what we have and report where we stopped
            raise GenerationStopped(f"wrote {written}; stopped at {p['id']}: {error}") from error
        if not text or not text.strip():
            raise GenerationStopped(f"wrote {written}; stopped at {p['id']}: empty answer")
        record = {"id": p["id"], "kind": p["kind"], "model": model, "date": today,
                  "text": strip_markdown(text).strip()}
        with out_path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1
    return written


def check_generated(path: Path, prompts) -> list[str]:
    """List every problem in a file of generated texts; an empty list means it is ready to use."""
    problems, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        rid, text = record["id"], record["text"].strip()
        n_words = len(text.split())
        if rid in seen:
            problems.append(f"{rid}: duplicate")
            continue
        seen.add(rid)
        if not text:
            problems.append(f"{rid}: empty")
        elif text.lower().startswith(REFUSAL_STARTS):
            problems.append(f"{rid}: looks like a refusal")
        elif n_words < MIN_WORDS:
            problems.append(f"{rid}: too short ({n_words} words)")
        elif n_words > MAX_WORDS:
            problems.append(f"{rid}: too long ({n_words} words)")
        elif _WORD_COUNT_NOTE.search(text):
            problems.append(f"{rid}: has a word-count note")
    problems += [f"{p['id']}: missing" for p in prompts if p["id"] not in seen]
    return problems


def merge_claude(batch_dir: Path, prompts, out_path: Path, model: str, today: str) -> int:
    """Merge the subagents' replies (one <prompt id>.txt file each) into one file, in prompt order.

    Texts already in out_path are kept, so replies written on different days can be added
    later. The .txt files are deleted only after a successful merge.
    """
    reply_files = sorted(Path(batch_dir).glob("*.txt"))
    by_id = {p["id"]: p for p in prompts}
    done = _done_ids(Path(out_path))
    new = {}
    for reply in reply_files:
        rid = reply.stem
        if rid not in by_id or rid in done:
            raise ValueError(f"unexpected or repeated id {rid!r} ({reply.name})")
        new[rid] = strip_markdown(reply.read_text()).strip()
    with Path(out_path).open("a") as f:
        for p in prompts:
            if p["id"] in new:
                record = {"id": p["id"], "kind": p["kind"], "model": model, "date": today, "text": new[p["id"]]}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    for reply in reply_files:
        reply.unlink()
    return len(new)


def read_env_key(name: str = "GEMINI_API_KEY", path: Path = Path(".env")) -> str:
    """Read one key from the .env file. The value is never printed, even when something is wrong."""
    path = Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                value = value.strip().strip('"').strip("'")
                if value:
                    return value
    raise SystemExit(f"No {name} found in {path}. Add a line '{name}=<your key>' to the .env file.")


def with_retries(write: Callable[[str], str], waits=RETRY_WAITS, sleep=time.sleep) -> Callable[[str], str]:
    """Retry calls that fail for a moment (server busy, too many requests, no answer in time).

    Any other error, or one that outlasts every wait (such as the free tier's daily limit),
    is raised, so generate() stops and keeps what it has written.
    """

    def retrying(prompt: str) -> str:
        for wait in (*waits, None):
            try:
                return write(prompt)
            except Exception as error:
                code = getattr(error, "code", None)
                timed_out = "timeout" in type(error).__name__.lower()  # e.g. httpx.ReadTimeout, which has no code
                if wait is None or not (code in TEMPORARY_ERRORS or timed_out):
                    raise
                print(f"  Gemini call failed ({code or type(error).__name__}); trying again in {wait} s", flush=True)
                sleep(wait)
        raise AssertionError("unreachable")

    return retrying


def gemini_writer(api_key: str, model: str) -> Callable[[str], str]:
    """A function that sends one prompt to Gemini and returns its answer, pausing between calls."""
    from google import genai  # imported here so the rest of the module works without it
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=SECONDS_PER_CALL * 1000))
    first_call = True

    def write(prompt: str) -> str:
        nonlocal first_call
        if not first_call:
            time.sleep(SECONDS_BETWEEN_CALLS)
        first_call = False
        return client.models.generate_content(model=model, contents=prompt).text or ""

    return write


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models")
    commands.add_parser("check")
    for name in ("gemini", "merge-claude"):
        commands.add_parser(name).add_argument("--model", required=True)
    args = parser.parse_args(argv)
    prompts = load_prompts()
    today = datetime.date.today().isoformat()

    if args.command == "models":
        from google import genai

        client = genai.Client(api_key=read_env_key())
        for m in client.models.list():
            if "flash" in m.name and "generateContent" in (m.supported_actions or []):
                print(m.name.removeprefix("models/"))
    elif args.command == "gemini":
        writer = with_retries(gemini_writer(read_env_key(), args.model))
        try:
            written = generate(prompts, writer, GEMINI_PATH, args.model, today)
        except GenerationStopped as stop:
            print(f"Stopped early ({stop}). Run the same command again later to carry on.")
            return 1
        print(f"wrote {written} new texts to {GEMINI_PATH}")
    elif args.command == "merge-claude":
        merged = merge_claude(CLAUDE_BATCH_DIR, prompts, CLAUDE_PATH, args.model, today)
        print(f"merged {merged} texts into {CLAUDE_PATH}")
    elif args.command == "check":
        all_good = True
        for path in (CLAUDE_PATH, GEMINI_PATH):
            if not path.exists():
                print(f"{path.name}: not made yet")
                all_good = False
                continue
            problems = check_generated(path, prompts)
            count = len(_done_ids(path))
            print(f"{path.name}: {count} texts, " + ("no problems" if not problems else f"{len(problems)} problems:"))
            for problem in problems:
                print("  " + problem)
            all_good &= not problems
        return 0 if all_good else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
