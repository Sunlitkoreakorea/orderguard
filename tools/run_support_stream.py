"""Execute the unchanged frozen component diagnostic as model outputs arrive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import audit_output_support
from audit_output_support import audit
from evaluate_benchmark_outputs import input_group, wait_for_neural_outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.output.with_suffix(".plan.json").read_text(encoding="utf-8"))
    code_hash = hashlib.sha256(Path(audit_output_support.__file__).read_bytes()).hexdigest()
    if frozen["code_sha256"] != code_hash:
        raise RuntimeError("diagnostic method changed after freeze")
    plan = json.loads((args.benchmark / "validation_plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    cache = {}
    rows = []
    for scene in manifest["scenes"]:
        wait_for_neural_outputs(args.benchmark, scene["scene_id"], plan["models"])
        paths = sorted((args.benchmark / scene["scene_id"] / "outputs").glob("*.mp4"))
        if {p.stem for p in paths} != set(plan["models"] + plan["baselines"]):
            raise RuntimeError(f"missing/extra outputs: {scene['scene_id']}")
        pending = [p for p in paths if (input_group(scene), p.stem) not in cache]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for path, result in zip(pending, pool.map(lambda p: audit(scene, p), pending)):
                cache[(input_group(scene), path.stem)] = result
        for path in paths:
            row = dict(cache[(input_group(scene), path.stem)])
            row["scene_id"] = scene["scene_id"]
            row["split"] = scene["validation_split"]
            rows.append(row)
        print(f"support_scene={scene['scene_id']} rows={len(rows)}", flush=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".execution.json").write_text(json.dumps({
        "diagnostic_code_sha256": code_hash,
        "orchestrator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "distinct_outputs": len(cache), "rows": len(rows),
        "method_unchanged": True,
    }, indent=2), encoding="utf-8")
    print(f"support_completed={len(rows)}")


if __name__ == "__main__":
    main()
