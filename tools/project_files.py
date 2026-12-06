"""Where the project's files are, and two small things many tools do with them.

On 2026-11-21 the report material (writing aids, report figures, the development log, the English
README) moved into the folder `IMLO 관련`. In the submission archive those files sit at their old
places next to the code. `report_path` gives the right place in both layouts, so no tool needs its
own test for that folder.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "IMLO 관련"


def report_path(relative: str) -> Path:
    """A report-side file or folder: under `IMLO 관련` where that folder exists, else at the project root."""
    return (REPORT if REPORT.is_dir() else ROOT) / relative


def read_jsonl(*paths: Path) -> list[dict]:
    """All rows of one or more .jsonl record files, in file order."""
    return [json.loads(line) for p in paths for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]


def require(path: Path, what: str) -> Path:
    """Stop with a plain message when a tool needs something the submission archive does not contain."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{what} is not here: {path}\nIt is not part of the submission archive; README_EN.md says where it comes from.")
    return path
