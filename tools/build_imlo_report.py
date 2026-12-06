"""Create descriptive tables and plots. No human inference or significance claim."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from evaluate_benchmark_outputs import input_group


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(row: dict, key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value != "" else None


def summarize(rows: list[dict], threshold: float) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["algorithm"], row.get("input_identifiable", "False"))].append(row)
    summaries = []
    for (algorithm, identifiable), members in sorted(groups.items()):
        valid = [r for r in members if number(r, "estimated_gap_ms") is not None]
        by_input = defaultdict(list)
        for row in valid:
            by_input[row["input_group"]].append(row)
        commitments = [mean(abs(float(r["estimated_gap_ms"])) for r in g) for g in by_input.values()]
        reversals = sum(float(r["signed_order_evidence_ms"]) > threshold for r in valid)
        quality = [float(r["ssim_full_frame"]) for r in members if r.get("ssim_full_frame", "")]
        summaries.append({
            "algorithm": algorithm, "input_identifiable": identifiable,
            "truth_scenes": len(members), "valid_scenes": len(valid),
            "unique_inputs": len({r["input_group"] for r in members}),
            "valid_unique_inputs": len(by_input),
            "detection_coverage": len(valid) / len(members), "threshold_ms": threshold,
            "mean_abs_output_gap_ms_by_input": mean(commitments) if commitments else None,
            "commitment_fraction_by_input": mean(g > threshold for g in commitments) if commitments else None,
            "reversal_fraction_descriptive": reversals / len(valid) if valid else None,
            "mean_ssim_descriptive": mean(quality) if quality else None,
        })
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    (args.output / "scene_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    run_manifest = args.benchmark / "neural_run_manifest.json"
    if run_manifest.exists():
        shutil.copy2(run_manifest, args.output / "neural_run_manifest.json")
    environment = {"python": sys.version, "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "Pillow", "matplotlib")},
        "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]}
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    with args.metrics.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("empty metrics")
    identities = set()
    for row in rows:
        identity = (row["scene_id"], row["algorithm"])
        if identity in identities:
            raise ValueError(f"duplicate metric row: {identity}")
        identities.add(identity)
        scene = scenes[row["scene_id"]]
        expected = input_group(scene)
        if row["input_group"] != expected:
            raise ValueError(f"incorrect input group: {identity}")
        for i in (0, 1):
            source = args.benchmark / row["scene_id"] / "input" / f"frame_{i}.png"
            if file_hash(source) != scene[f"input_frame_{i}_sha256"]:
                raise ValueError(f"input changed: {source}")
    thresholds = (0.0, 6.25, 12.5, 25.0)
    summary = summarize(rows, 12.5)
    write_csv(args.output / "algorithm_summary.csv", summary)
    write_csv(args.output / "threshold_sensitivity.csv", [s for t in thresholds for s in summarize(rows, t)])
    by_input = defaultdict(list)
    for scene in scenes.values():
        by_input[input_group(scene)].append(scene)
    assignments = []
    # Assign the entire input group, including all possible ground truths, to one split.
    for group, members in sorted(by_input.items()):
        digest = hashlib.sha256(("imlo-20261102:" + group).encode()).digest()
        split = "heldout" if int.from_bytes(digest[:4], "big") % 4 == 0 else "development"
        for scene in members:
            assignments.append({"scene_id": scene["scene_id"], "input_group": group, "split": split})
    write_csv(args.output / "grouped_split.csv", assignments)
    audit = []
    for algorithm in sorted({r["algorithm"] for r in rows}):
        for group, members in sorted(by_input.items()):
            selected = [r for r in rows if r["algorithm"] == algorithm and r["input_group"] == group]
            hashes = {file_hash(args.benchmark / r["scene_id"] / "outputs" / f"{algorithm}.mp4") for r in selected}
            audit.append({"algorithm": algorithm, "input_group": group,
                "expected_scenes": len(members), "found_scenes": len(selected),
                "unique_output_hashes": len(hashes),
                "same_input_same_output": len(hashes) == 1 and len(selected) == len(members)})
    write_csv(args.output / "input_audit.csv", audit)
    missing = [f"{s}/{a}" for s in scenes for a in {r["algorithm"] for r in rows}
               if (s, a) not in identities]
    content = [
        "# IMLO technical pilot: VISTA-02 OrderGuard", "",
        "Generated from actual model outputs. This file is a technical record, not a submission paper.", "",
        f"Ground-truth scenes: {len(scenes)}. Distinct ordered input pairs: {len(by_input)}.",
        f"Evaluated output/truth combinations: {len(rows)}. Missing combinations: {len(missing)}.",
        "Human participants: none in this analysis. No claim about human error prediction is supported.", "",
        "| Algorithm | Valid / total | Unique inputs | Mean absolute output gap (ms) | Gap > 12.5 ms | SSIM |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        def fmt(value):
            return "NA" if value is None else f"{value:.4f}"
        content.append(f"| {s['algorithm']} ({s['input_identifiable']}) | {s['valid_scenes']}/{s['truth_scenes']} | "
            f"{s['unique_inputs']} | {fmt(s['mean_abs_output_gap_ms_by_input'])} | "
            f"{fmt(s['commitment_fraction_by_input'])} | {fmt(s['mean_ssim_descriptive'])} |")
    content += ["", "## Interpretation limits", "",
        "Identical endpoints can admit opposite true event orders. A deterministic output cannot recover both. "
        "For symmetrically paired opposite truths, any strictly nonzero output order is wrong for half the truths by construction. "
        "A 50% reversal rate here is therefore not an empirical discovery about model quality.", "",
        "Absolute output gap measures output commitment, not calibrated uncertainty or proven perceptual harm. "
        "The 12.5 ms threshold is one output frame, not an established human perception threshold. "
        "Sensitivity results include other thresholds.", "",
        "Inputs, not ground-truth alternatives, are the independent grouping unit. No p-values or confidence "
        "intervals are reported for this small fixed pilot. Geometry variants are synthetic test cases, not human participants.", "",
        "SSIM/PSNR use FFmpeg against encoded reference frames and include endpoints/background. "
        "They can be inflated by static pixels. They do not establish which output a viewer believes.", "",
        "RIFE v4.6 / IFRNet GoPro / CAIN are older ncnn-Vulkan implementations, not current SOTA. "
        "CAIN uses recursive midpoints; other models use direct time queries. Model and inference schedule "
        "effects are confounded, so rankings must not be attributed to architecture alone.", "",
        "The grouped split is fixed for future evaluation. Current tables describe all pilot data and do not "
        "claim untouched held-out validation. Any changes informed by these results require a new frozen test set.", "",
        f"Same-input consistency audit failures: {sum(not a['same_input_same_output'] for a in audit)}.",
        "", "## Detector coverage gate (95%)", "",
        *[f"- {s['algorithm']}: {'PASS' if s['detection_coverage'] >= .95 else 'FAIL'} "
          f"({s['valid_scenes']}/{s['truth_scenes']}). Passing coverage is not independent validation of crossing accuracy."
          for s in summary],
        "", "## Reproducibility", "",
        f"Metrics SHA256: {file_hash(args.metrics)}",
        f"Scene manifest SHA256: {file_hash(args.benchmark / 'manifest.json')}",
    ]
    (args.output / "technical_report.md").write_text("\n".join(content) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, coverage) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, gridspec_kw={"width_ratios": [3, 1]})
    labels = [s["algorithm"] + (" (control)" if s["input_identifiable"] == "True" else "") for s in summary]
    values = [s["mean_abs_output_gap_ms_by_input"] for s in summary]
    ax.barh(labels, [v if v is not None else 0 for v in values])
    for index, value in enumerate(values):
        if value is None:
            ax.text(0.2, index, "Not measurable", va="center", fontsize=8)
    ax.axvline(12.5, color="black", linestyle="--", linewidth=1, label="One output frame (12.5 ms)")
    ax.set_xlabel("Mean absolute generated event gap (ms), weighted by unique input")
    ax.set_title(f"Descriptive pilot: {len(by_input)} distinct input pairs")
    ax.legend(fontsize=8)
    coverage.barh(labels, [s["detection_coverage"] * 100 for s in summary], color="gray")
    coverage.axvline(95, color="black", linestyle="--", linewidth=1)
    coverage.set_xlim(0, 105)
    coverage.set_xlabel("Detection coverage (%)")
    coverage.set_title("Missingness reported")
    fig.tight_layout()
    fig.savefig(args.output / "output_commitment.png", dpi=180)
    plt.close(fig)
    print(f"report={args.output} scenes={len(scenes)} unique_inputs={len(by_input)} missing={len(missing)}")


if __name__ == "__main__":
    main()
