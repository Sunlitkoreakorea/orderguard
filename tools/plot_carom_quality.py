"""Figure for the source-quality check: share of cases the input-only check certified, and the
number of wrong-order certifications, for each resolution x compression x exposure.

Usage: python tools/plot_carom_quality.py --input trust-study/quality
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

RES = ("1080p", "720p", "480p", "360p")
CRFS = (18, 28, 38)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("trust-study/quality"))
    args = ap.parse_args()
    data = json.loads((args.input / "summary.json").read_text(encoding="utf-8"))
    base = data["original_frames"]
    conds = data["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(left=0.07, right=0.88, top=0.84, bottom=0.17, wspace=0.25)
    for ax, exposure, title in zip(axes, ("short", "long"),
                                   ("short exposure (the real 1/30 s frames)", "long exposure (frames averaged over each interval)")):
        cov = np.full((len(RES), len(CRFS)), np.nan)
        for i, r in enumerate(RES):
            for j, c in enumerate(CRFS):
                s = conds.get(f"{r} crf{c} {exposure}")
                if s is None:
                    continue
                cov[i, j] = 100 * s["coverage"]
                wrong = s["reverse"]
                ax.text(j, i, f"{cov[i, j]:.0f}%\n{wrong} wrong", ha="center", va="center", fontsize=10,
                        color="white" if cov[i, j] > 35 else "black", fontweight="bold" if wrong else "normal")
                if wrong:
                    ax.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False, ec="red", lw=2))
        im = ax.imshow(cov, cmap="Blues", vmin=0, vmax=70)
        ax.set_xticks(range(len(CRFS)), [f"CRF {c}" for c in CRFS])
        ax.set_yticks(range(len(RES)), RES)
        ax.set_xlabel("H.264 compression (higher = stronger)")
        ax.set_title(title, fontsize=10)
    cax = fig.add_axes([0.9, 0.2, 0.018, 0.6])
    fig.colorbar(im, cax=cax, label="% of 5100 cases certified")
    fig.suptitle(f"Carom clip: source quality vs. the input-only order check\n"
                 f"(original frames: {100 * base['certified'] / base['cases']:.0f}% certified, {base['reverse']} wrong; "
                 f"cell = % certified and number of wrong-order certifications; red box = at least one wrong)", fontsize=10)
    fig.text(0.01, 0.01, 'Frames: "Carom billiards" by billclub, Wikimedia Commons, CC BY 3.0 (degraded copies)',
             fontsize=7, color="gray")
    out = args.input / "fig_quality_map.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
