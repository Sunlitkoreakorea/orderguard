"""Why an interpolated clip shows the wrong order: position over time for chosen clips.

For each object: the true path (from the motion formula), the recorded input
frames, a straight line through them, and where RIFE / IFRNet drew the object in
their in-between frames. Presentation only, written after the holdout results
were seen; the clips are named on the command line.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from project_files import require  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import run_trust_study as study  # noqa: E402

MODELS = {"neural_rife_v46": ("RIFE v4.6", "x"), "neural_ifrnet_gopro": ("IFRNet GoPro", "+")}
INK = {"red": "tab:red", "blue": "tab:blue"}


def panel(ax, seed: int, stride: int, work: Path) -> None:
    scene = next(s for s in study.scenes_for("holdout") if s["seed"] == seed)
    times = np.arange(study.FRAMES) / study.FPS
    reference = np.stack([study.render(scene, t) for t in times])
    indices = list(range(0, study.FRAMES, stride))
    inputs = [reference[i] for i in indices]
    crossing = {c: scene["motions"][c]["crossing"] for c in ("red", "blue")}
    mid = np.mean(list(crossing.values()))
    window = (mid - 1.6 * stride / study.FPS, mid + 1.6 * stride / study.FPS)
    fine = np.linspace(*window, 400)
    shown = {}
    for model, (label, marker) in MODELS.items():
        output, _ = study.neural_frames(model, inputs, stride, work, ROOT / "vendor")
        read = study.read_order(scene, output)
        shown[label] = read
        for color in ("red", "blue"):
            _, track = study.progress_track(scene, output, color)
            keep = [k for k in range(study.FRAMES) if window[0] <= times[k] <= window[1] and k not in indices]
            ax.plot(1000 * times[keep], [track[k] for k in keep], marker, color=INK[color], ms=5, alpha=.8,
                    label=f"{label} output ({color})")
    for color in ("red", "blue"):
        m = study.Motion(**scene["motions"][color])
        ax.plot(1000 * fine, [study.progress_at(t, scene["family"], m) for t in fine], "-", color=INK[color],
                lw=1.6, alpha=.45, label=f"true path ({color})")
        _, track = study.progress_track(scene, inputs, color)
        rec_t = 1000 * times[indices]
        ax.plot(rec_t, track, "--", color=INK[color], lw=.9)
        ax.plot(rec_t, track, "o", color=INK[color], mec="black", ms=7, label=f"recorded frame ({color})")
        ax.axvline(1000 * crossing[color], color=INK[color], lw=.8, ls=":")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xlim(1000 * window[0], 1000 * window[1])
    lo = min(study.progress_at(t, scene["family"], study.Motion(**scene["motions"][c])) for t in window for c in ("red", "blue"))
    hi = max(study.progress_at(t, scene["family"], study.Motion(**scene["motions"][c])) for t in window for c in ("red", "blue"))
    ax.set_ylim(lo - 2, hi + 2)
    gaps = ", ".join(f"{k} {v['gap_ms']:+.1f} ms" if v["measured"] else f"{k} unmeasurable" for k, v in shown.items())
    ax.set_title(f"seed {seed}, {study.FPS // stride} fps input: true blue-red gap {scene['true_gap_ms']:+.1f} ms; shown: {gaps}",
                 fontsize=8)
    ax.set_xlabel("time (ms); dotted verticals = true crossing times")
    ax.set_ylabel("pixels past the finish line")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--stride", type=int, choices=study.STRIDES, default=8)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(ROOT / "vendor", "The folder with the model binaries")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(args.seeds), 1, figsize=(8.5, 4.2 * len(args.seeds)), squeeze=False)
    for ax, seed in zip(axes[:, 0], args.seeds):
        panel(ax, seed, args.stride, args.work)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, .07 if len(args.seeds) > 1 else .12, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    print(args.output)


if __name__ == "__main__":
    main()
