"""Separate runtime diagnostic. Never replaces videos already annotated by a human."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from run_density_followup import ROOT, MODELS
from run_neural_benchmark import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = MODELS["neural_cain"]
    package = ROOT / "vendor" / spec["package"]
    inputs = ROOT / "benchmark-density-20261102/scene_243/stride_2/input"
    commands = {
        "third_pair_alone_default_threads": [str(package / spec["executable"]), "-0", str(inputs / "00000003.png"),
            "-1", str(inputs / "00000004.png"), "-o", str(output / "pair.png"), "-m", str(package / spec["model"]), "-j", "1:2:2"],
        "whole_directory_single_processing_thread": [str(package / spec["executable"]), "-i", str(inputs),
            "-o", str(output / "serial"), "-m", str(package / spec["model"]), "-j", "1:1:1"],
    }
    (output / "serial").mkdir()
    records = []
    for name, command in commands.items():
        started = time.perf_counter()
        result = subprocess.run(command, cwd=package, capture_output=True, text=True, errors="replace")
        (output / (name + ".stdout.txt")).write_text(result.stdout, encoding="utf-8")
        (output / (name + ".stderr.txt")).write_text(result.stderr, encoding="utf-8")
        paths = [output / "pair.png"] if name.startswith("third_pair") else sorted((output / "serial").glob("*.png"))[:33]
        black = []
        for i, path in enumerate(paths):
            if path.exists() and np.array(Image.open(path)).max() == 0:
                black.append(i)
        records.append({"name": name, "command": command, "returncode": result.returncode,
            "seconds": time.perf_counter() - started, "inspected_frames": sum(p.exists() for p in paths),
            "full_black_indices": black})
    report = {"role": "runtime diagnostic on one scene, not replacement human data",
        "executable_sha256": sha256(package / spec["executable"]),
        "original_directory_black_indices": list(range(5, 33, 2)), "checks": records,
        "interpretation": "Preserve original outputs. Do not attribute whole-black frames to the CAIN research method before implementation/runtime validity is established."}
    (output / "diagnostic.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
