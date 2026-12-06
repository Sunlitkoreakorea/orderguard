"""Build the code archive of the submission: the Python source, its tests, the documents that explain
how to run it, and the recorded results (no videos, no model binaries).

Every file keeps the place it has always had in the archive, next to the code, also when it now lives in
the report folder on disk (see project_files.report_path). A file named here that is missing stops the
build; a folder that is missing is not silently skipped either.

Usage: python tools/package_imlo.py --output <archive.zip>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from project_files import ROOT, report_path

LIMIT = 150_000_000
CODE_FOLDERS = ("src", "tools", "tests")
ROOT_DOCUMENTS = ("README.md", "research_protocol.md", "literature_scope.md", "requirements.txt",
                  "tools/evidence_review_template.html")          # the template is read by make_evidence_review.py
REPORT_DOCUMENTS = ("README_EN.md", "IMLO_development.md", "results/imlo_pilot_metrics.csv")
# .npy / .npz = measured positions the analysis tools read; .txt / .html = the review key and page; .pkl = the trained verifiers
RECORD_SUFFIXES = (".md", ".json", ".jsonl", ".csv", ".png", ".npy", ".npz", ".txt", ".html", ".pkl")


def members() -> list[tuple[Path, str]]:
    """(file on disk, name in the archive) for everything that goes in."""
    out = []
    for folder in CODE_FOLDERS:
        out += [(p, f"{folder}/{p.name}") for p in (ROOT / folder).glob("*.py")]
    out += [(ROOT / name, name) for name in ROOT_DOCUMENTS]
    out += [(report_path(name), name) for name in REPORT_DOCUMENTS]
    pilot = report_path("results/imlo-pilot")
    out += [(p, f"results/imlo-pilot/{p.name}") for p in pilot.glob("*")]
    for base in dict.fromkeys((ROOT / "trust-study", report_path("trust-study"))):      # the records, then the report-side notes and figures
        out += [(p, "trust-study/" + p.relative_to(base).as_posix()) for p in base.rglob("*") if p.suffix in RECORD_SUFFIXES]
    out = sorted((p, name) for p, name in out if p.is_file() or name in ROOT_DOCUMENTS + REPORT_DOCUMENTS)
    missing = [name for p, name in out if not p.is_file()] + ([] if pilot.is_dir() else [str(pilot)])
    if missing:
        raise SystemExit("cannot build the archive, missing: " + ", ".join(missing))
    names = [name for _, name in out]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SystemExit("two files would get the same name in the archive: " + ", ".join(twice))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = members()
    records = [{"path": name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p, name in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
        for p, name in files:
            archive.write(p, name)
        archive.writestr("package_manifest.json", json.dumps({"files": records,
            "excludes": ["vendor executables / weights of the interpolation models", "raw videos (URLs and hashes are in the protocols)"],
            "status": "development snapshot; no completed submission paper"}, indent=2))
    if args.output.stat().st_size > LIMIT:
        raise RuntimeError("package exceeds the 150 MB limit")
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    print(f"package={args.output} bytes={args.output.stat().st_size} files={len(files)}")


if __name__ == "__main__":
    main()
