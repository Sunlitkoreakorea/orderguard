"""Draw one clip around the crossing: true 240 fps frames vs. an interpolated output.

Recorded input frames are outlined in green. The scene and the model output are
regenerated deterministically from the seed, so nothing is selected by hand
beyond the clip named on the command line.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_trust_study as study  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(study.SPLITS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stride", type=int, choices=study.STRIDES, required=True)
    parser.add_argument("--method", choices=(*study.NEURAL, *study.BASELINES), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scene = next(s for s in study.scenes_for(args.split) if s["seed"] == args.seed)
    reference = np.stack([study.render(scene, k / study.FPS) for k in range(study.FRAMES)])
    indices = list(range(0, study.FRAMES, args.stride))
    inputs = [reference[i] for i in indices]
    if args.method in study.NEURAL:
        output, _ = study.neural_frames(args.method, inputs, args.stride, args.work, ROOT / "vendor")
    else:
        output = study.baseline_frames(args.method, inputs, args.stride)
    read = study.read_order(scene, output)
    truth = {c: scene["motions"][c]["crossing"] for c in ("red", "blue")}
    centre = int(round(np.mean(list(truth.values())) * study.FPS))
    span = range(max(0, centre - args.stride), min(study.FRAMES, centre + args.stride + 1))
    x0 = max(0, scene["finish_x"] - 90)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(span), figsize=(1.3 * len(span), 3.2))
    for col, k in enumerate(span):
        for row, frames in enumerate((reference, output)):
            ax = axes[row, col]
            ax.imshow(frames[k][90:271, x0:x0 + 180])
            ax.set_xticks([]), ax.set_yticks([])
            if k in indices:
                for side in ax.spines.values():
                    side.set_edgecolor("limegreen"), side.set_linewidth(3)
            if row == 0:
                ax.set_title(f"{1000 * k / study.FPS:.1f} ms", fontsize=7)
    axes[0, 0].set_ylabel("truth", fontsize=8)
    axes[1, 0].set_ylabel(args.method.replace("neural_", ""), fontsize=8)
    shown = "unmeasurable" if not read["measured"] else f"{read['gap_ms']:+.1f} ms"
    fig.suptitle(f"seed {args.seed}, {study.FPS // args.stride} fps input, true blue-red gap "
                 f"{scene['true_gap_ms']:+.1f} ms, shown {shown} (green = recorded frame)", fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    print(args.output, read["order"], scene["true_gap_ms"])


if __name__ == "__main__":
    main()
