"""Figures for one real-footage case (presentation only; the case is named on the command line
after the results were seen).

Top: the outer balls' gaps over time around one collision - dense truth, the kept
(recorded) frames, and what RIFE / IFRNet drew in between. Bottom: the frames
themselves around the collision (truth vs. each model), recorded frames outlined.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from project_files import require  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import run_real_cradle as rc  # noqa: E402

MODELS = {"neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--contact", type=int, required=True)
    parser.add_argument("--stride", type=int, choices=rc.STRIDES, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--d", type=float, default=25)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.video, "The cradle video")
    require(ROOT / "vendor", "The folder with the model binaries")

    import json
    truth = json.loads((ROOT / "trust-study" / "real" / "truth.json").read_text(encoding="utf-8"))
    collision = next(c for c in truth["collisions"] if c["contact_frame"] == args.contact)
    frames = rc.decode(args.video)
    static = rc.static_columns(frames.shape[2])
    pad = 3 * args.stride
    lo, hi = args.contact - rc.WINDOW - pad, args.contact + rc.WINDOW + pad
    start = lo + (args.phase - lo) % args.stride
    idx = np.arange(start, hi + 1, args.stride)
    dense_t = np.arange(lo, hi + 1)
    truth_gaps = rc.gap_series(frames[lo:hi + 1], static)
    outputs = {}
    for model in MODELS:
        dense, _ = rc.neural_dense(model, frames[idx], args.stride, args.work, ROOT / "vendor")
        outputs[model] = (idx[0] + np.arange(len(dense)), dense, rc.gap_series(dense, static))
    input_gaps = rc.gap_series(frames[idx], static)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    before = int(max(i for i in idx if i <= args.contact))
    after = int(min(i for i in idx if i > args.contact))
    strip = list(range(before, after + 1))
    window = (args.contact - rc.WINDOW, args.contact + rc.WINDOW)
    inc, out = collision["incoming"], collision["outgoing"]

    def clean(t, gaps):
        sel = (t >= window[0]) & (t <= window[1])
        a, b = rc.sanitize(gaps[sel, inc], gaps[sel, out])
        return t[sel], a, b

    def times(t, a, b):
        tc, _ = rc.crossing(t.astype(float), args.d - a, window[0])
        te, _ = rc.crossing(t.astype(float), b - args.d, window[0])
        return tc, te

    series = {"truth": clean(dense_t, truth_gaps)}
    series.update({MODELS[m]: clean(outputs[m][0], outputs[m][2]) for m in MODELS})
    rec = clean(idx, input_gaps)
    height = 3.6 + 0.8 * len(strip)
    fig = plt.figure(figsize=(12, height))
    split = 1 - 3.4 / height
    ax = fig.add_subplot(fig.add_gridspec(1, 1, left=.07, right=.99, top=.95, bottom=split + .02)[0, 0])
    grid = fig.add_gridspec(len(strip), 3, left=.07, right=.99, top=split - .05, bottom=.03, wspace=.03, hspace=.12)
    style = {"truth": ("-", 2.2, .45), "RIFE v4.6": ("x--", 1, .9), "IFRNet GoPro": ("+:", 1, .9)}
    summary = []
    for name, (t, a, b) in series.items():
        ls, lw, alpha = style[name]
        ax.plot(t, a, ls, color="tab:orange", lw=lw, alpha=alpha, label=f"{name}: incoming ball (cause)")
        ax.plot(t, b, ls, color="tab:purple", lw=lw, alpha=alpha, label=f"{name}: outgoing ball (effect)")
        tc, te = times(t, a, b)
        if tc is not None and te is not None:
            summary.append(f"{name}: cause {tc:.1f}, effect {te:.1f} -> {'cause first' if tc < te else 'EFFECT FIRST'}")
    ax.plot(rec[0], rec[1], "o", color="tab:orange", mec="black", ms=9, label="recorded frame (kept)")
    ax.plot(rec[0], rec[2], "o", color="tab:purple", mec="black", ms=9)
    ax.axhline(args.d, color="black", lw=.8, ls=":")
    ax.axvspan(before, after, color="gold", alpha=.08)
    ax.set_xlim(before - args.stride / 2, after + args.stride / 2)
    ax.set_ylim(-3, rc.GAP_CLIP + 3)
    ax.set_xlabel("source frame of the slow-motion clip (shaded = frames the AI had to invent)")
    ax.set_ylabel("gap to neighbour ball (px)")
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    ax.set_title(f"Collision at frame {args.contact}, every {args.stride}th frame kept (event = gap crosses d = {args.d:g} px)\n"
                 + " | ".join(summary), fontsize=8.5)
    x0, x1 = 200, 640
    rows = [("truth (real slow motion)", None)] + [(MODELS[m], outputs[m]) for m in MODELS]
    for r, k in enumerate(strip):
        for c, (label, source) in enumerate(rows):
            sub = fig.add_subplot(grid[r, c])
            image = frames[k] if source is None else source[1][int(k - source[0][0])]
            sub.imshow(image[25:105, x0:x1])
            sub.set_xticks([]), sub.set_yticks([])
            if k in idx:
                for spine in sub.spines.values():
                    spine.set_edgecolor("limegreen"), spine.set_linewidth(3)
            if r == 0:
                sub.set_title(label, fontsize=9)
            if c == 0:
                sub.set_ylabel(f"{k}" + (" kept" if k in idx else ""), fontsize=8, rotation=0, ha="right", va="center")
    fig.text(.01, .005, "Frames: \"Newton's cradle slo mo\" by Nigos, Wikimedia Commons, CC BY-SA 3.0 (cropped; interpolated rows generated)",
             fontsize=6, color="dimgray")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(args.output)


if __name__ == "__main__":
    main()
