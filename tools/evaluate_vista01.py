from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orderguard import evaluate_video  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.spec.read_text(encoding="utf-8"))
    fieldnames = [
        "stimulus_id",
        "trial_class",
        "condition",
        "actual_order",
        "estimated_gap_ms",
        "true_gap_ms",
        "temporal_gap_error_ms",
        "order_reversal",
        "signed_order_evidence_ms",
        "opposite_order_strength_ms",
        "red_crossing_seconds",
        "blue_crossing_seconds",
        "detected_red_frames",
        "detected_blue_frames",
    ]
    rows: list[dict[str, object]] = []
    for stimulus in manifest["stimuli"]:
        for condition in ("hold", "vfi"):
            video = args.videos / f"{stimulus['stimulus_id']}_{condition}.mp4"
            metrics = evaluate_video(
                video,
                finish_x=620,
                object_radius=24,
                direction=int(stimulus["direction"]),
                true_red_crossing_seconds=float(stimulus["red_crossing_time"]),
                true_blue_crossing_seconds=float(stimulus["blue_crossing_time"]),
            )
            rows.append(
                {
                    "stimulus_id": stimulus["stimulus_id"],
                    "trial_class": stimulus["trial_class"],
                    "condition": condition,
                    "actual_order": stimulus["actual_order"],
                    **metrics.to_dict(),
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    reversed_rows = [row for row in rows if row["order_reversal"] is True]
    print(f"evaluated={len(rows)} reversed={len(reversed_rows)} output={args.output}")


if __name__ == "__main__":
    main()

