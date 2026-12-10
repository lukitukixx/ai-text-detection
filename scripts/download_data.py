"""Download the public data this project uses into data/ (git ignores that folder).

Run from the project folder:  uv run python scripts/download_data.py

Files already present at the expected size are skipped, so running it twice is safe.
Nothing downloaded here is committed or republished: only counts and percentages are.
"""

import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")

MAGE = "https://huggingface.co/datasets/yaful/MAGE/resolve/main/"
STANFORD_HF = "https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias/resolve/main/"
STANFORD_GITHUB = (
    "https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/main/"
    "Data_and_Results/Human_Data/"
)

# (where to download from, file name in data/, expected size in bytes)
FILES = [
    (MAGE + "train.csv", "train.csv", 403_744_528),
    (MAGE + "valid.csv", "valid.csv", 72_276_577),
    (MAGE + "test.csv", "test.csv", 71_739_623),
    (MAGE + "test_ood_set_gpt.csv", "test_ood_set_gpt.csv", 2_191_864),
    (MAGE + "test_ood_set_gpt_para.csv", "test_ood_set_gpt_para.csv", 3_614_100),
    (STANFORD_HF + "all_data.json", "toefl_all_data.json", 951_858),
    (STANFORD_GITHUB + "HewlettStudentEssay_real_88/data.json", "us_8th_grade.json", 187_850),
]


def download(url: str, dest: Path) -> None:
    """Download url to dest through a temporary file, so a broken download never looks complete."""
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    partial.replace(dest)


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    problems = 0
    for url, name, expected in FILES:
        dest = DATA_DIR / name
        if dest.exists() and dest.stat().st_size == expected:
            status = "already here"
        else:
            download(url, dest)
            status = "downloaded"
        size = dest.stat().st_size
        ok = size == expected
        problems += not ok
        mark = "OK" if ok else f"WRONG SIZE (expected {expected:,} bytes)"
        print(f"{name:28s} {size / 1e6:8.1f} MB  {status:12s} {mark}")
    if problems:
        print(f"{problems} file(s) have the wrong size")
        return 1
    print(f"all {len(FILES)} files OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
