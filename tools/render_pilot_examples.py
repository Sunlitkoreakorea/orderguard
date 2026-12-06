from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orderguard import probe_video, decode_rgb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--scene", default="scene_001")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.benchmark / args.scene
    paths = [directory / "ground_truth.mp4", *sorted((directory / "outputs").glob("neural*.mp4"))]
    fig, axes = plt.subplots(len(paths), 5, figsize=(13, 2.2 * len(paths)), squeeze=False)
    for row, path in enumerate(paths):
        info = probe_video(path)
        frames = decode_rgb(path, info)
        for column, index in enumerate((0, 8, 16, 24, 32)):
            ax = axes[row, column]
            ax.imshow(frames[index])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{1000 * index / info.fps:.0f} ms")
            if column == 0:
                ax.set_ylabel(path.stem, fontsize=9)
    fig.suptitle(f"Actual decoded frames: {args.scene}. Shared time grid, no retiming.")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
