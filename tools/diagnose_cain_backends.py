"""Compare existing GPU routes without modifying any previously reviewed output."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from frame_quality import full_black_indices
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
    cases = []
    for gpu in (0, 1):
        directory = output / f"gpu{gpu}_directory"
        directory.mkdir()
        cases.append((f"gpu{gpu}_directory", ["-i", str(inputs), "-o", str(directory), "-g", str(gpu)], directory))
    pair = output / "gpu0_pair.png"
    cases.append(("gpu0_pair", ["-0", str(inputs / "00000003.png"), "-1", str(inputs / "00000004.png"), "-o", str(pair), "-g", "0"], pair))
    records = []
    for name, arguments, target in cases:
        command = [str(package / spec["executable"]), *arguments, "-m", str(package / spec["model"]), "-j", "1:1:1"]
        started = time.perf_counter()
        try:
            result = subprocess.run(command, cwd=package, capture_output=True, text=True, errors="replace", timeout=180)
            code, stdout, stderr = result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired as error:
            code, stdout, stderr = None, str(error.stdout or ""), str(error.stderr or "")
        (output / f"{name}.stdout.txt").write_text(stdout, encoding="utf-8")
        (output / f"{name}.stderr.txt").write_text(stderr, encoding="utf-8")
        paths = sorted(target.glob("*.png"))[:33] if target.is_dir() else [target] if target.exists() else []
        frames = [np.array(Image.open(p).convert("RGB")) for p in paths]
        row = {"name": name, "command": command, "returncode": code, "seconds": time.perf_counter() - started,
            "frames": len(frames), "full_black_indices": full_black_indices(frames), "pixel_sha256": [sha256(p) for p in paths]}
        if target.is_dir() and len(frames) == 33:
            row["max_anchor_pixel_difference"] = max(int(np.abs(frames[i * 2].astype(np.int16) -
                np.array(Image.open(p).convert("RGB"), dtype=np.int16)).max()) for i, p in enumerate(sorted(inputs.glob("*.png"))))
        records.append(row)
        (output / "diagnostic.json").write_text(json.dumps({"cases": records}, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in row.items() if k not in ("command", "pixel_sha256")}), flush=True)
    if pair.exists():
        point = np.array(Image.open(pair).convert("RGB"), dtype=np.int16)
        for gpu in (0, 1):
            candidate = output / f"gpu{gpu}_directory/00000006.png"
            if candidate.exists():
                delta = np.abs(point - np.array(Image.open(candidate).convert("RGB"), dtype=np.int16))
                print(json.dumps({"directory_gpu": gpu, "difference_from_gpu0_fresh_pair_mean": float(delta.mean()), "max": int(delta.max())}))


if __name__ == "__main__":
    main()
