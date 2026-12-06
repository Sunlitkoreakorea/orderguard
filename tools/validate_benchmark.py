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
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(
        (args.benchmark / "manifest.json").read_text(encoding="utf-8")
    )
    failures: list[str] = []
    errors_ms: list[float] = []
    rows = []
    for scene in manifest["scenes"]:
        start_time = float(scene["start_time"])
        true_red = float(scene["red_crossing_time"]) - start_time
        true_blue = float(scene["blue_crossing_time"]) - start_time
        metrics = evaluate_video(
            args.benchmark / scene["scene_id"] / "ground_truth.mp4",
            finish_x=float(scene["finish_x"]),
            object_radius=float(scene["object_radius"]),
            direction=int(scene["direction"]),
            true_red_crossing_seconds=true_red,
            true_blue_crossing_seconds=true_blue,
        )
        if metrics.red_crossing_seconds is None or metrics.blue_crossing_seconds is None:
            failures.append(f"{scene['scene_id']}: missing crossing")
            rows.append({"scene_id": scene["scene_id"], "split": scene.get("validation_split", "pilot"),
                         "red_error_ms": None, "blue_error_ms": None, "within_one_frame": False})
            continue
        red_error = abs(metrics.red_crossing_seconds - true_red) * 1000
        blue_error = abs(metrics.blue_crossing_seconds - true_blue) * 1000
        errors_ms.extend((red_error, blue_error))
        frame_ms = 1000 / float(scene["target_fps"])
        rows.append({"scene_id": scene["scene_id"], "split": scene.get("validation_split", "pilot"),
                     "red_error_ms": red_error, "blue_error_ms": blue_error,
                     "within_one_frame": max(red_error, blue_error) < frame_ms})
        if max(red_error, blue_error) >= frame_ms:
            failures.append(
                f"{scene['scene_id']}: red={red_error:.3f}ms blue={blue_error:.3f}ms"
            )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if failures:
        raise SystemExit("validation failed\n" + "\n".join(failures))
    mean_error = sum(errors_ms) / len(errors_ms)
    print(
        f"validated={len(manifest['scenes'])} "
        f"mean_crossing_error_ms={mean_error:.3f} "
        f"max_crossing_error_ms={max(errors_ms):.3f}"
    )


if __name__ == "__main__":
    main()

