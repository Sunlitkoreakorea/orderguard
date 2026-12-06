"""Figure: wrong-order certifications and certified share, frozen tracker vs learned verifier,
for each source-quality condition (held-out camera shots).

Usage: python tools/plot_verifier_study.py --input trust-study/verifier
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RES = ("1080p", "720p", "480p", "360p")
CRFS = (18, 28, 38)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("trust-study/verifier"))
    ap.add_argument("--tau", default="0.9")
    args = ap.parse_args()
    data = json.loads((args.input / "summary.json").read_text(encoding="utf-8"))
    conds = data["conditions"]
    part = f"verifier_tau{args.tau}"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.13, wspace=0.16)
    for ax, exposure, title in zip(axes, ("short", "long"), ("short exposure", "long exposure (frames averaged over each interval)")):
        ax.set_xlim(-0.5, len(CRFS) - 0.5)
        ax.set_ylim(len(RES) - 0.5, -0.5)
        for i, r in enumerate(RES):
            for j, c in enumerate(CRFS):
                s = conds.get(f"{r} crf{c} {exposure}")
                if s is None:
                    continue
                f, v, g = s["frozen"], s[part], s[part + "_no_gap"]
                ok = g["reverse"] == 0
                ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, color="#d8f0de" if ok else "#f6d5d2"))
                ax.text(j, i - 0.17, f"wrong {f['reverse']} → {v['reverse']} → {g['reverse']}", ha="center", va="center",
                        fontsize=10, fontweight="bold", color="#1e6b3a" if ok else "#a3261d")
                pct = lambda x: f"{100 * x['certified'] / x['cases']:.0f}%"  # noqa: E731
                ax.text(j, i + 0.18, f"certified {pct(f)} → {pct(v)} → {pct(g)}", ha="center", va="center", fontsize=8.3)
        ax.set_xticks(range(len(CRFS)), [f"CRF {c}" for c in CRFS])
        ax.set_yticks(range(len(RES)), RES)
        ax.set_xlabel("H.264 compression (higher = stronger)")
        ax.set_title(title, fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    o = conds.get("original frames")
    orig = "" if o is None else (f"Original frames: wrong {o['frozen']['reverse']} → {o[part]['reverse']} → "
                                 f"{o[part + '_no_gap']['reverse']}.")
    fig.suptitle("Input-only order check on poorer source video (5100 cases per condition, held-out camera shots)\n"
                 f"each cell: frozen tracker → with learned ball verifier (threshold {args.tau}) → verifier + no-gap rule "
                 "(both balls found in every kept frame of the window)\n"
                 f"green = the last step made no wrong-order certification. {orig}", fontsize=9.5)
    fig.text(0.01, 0.01, 'Frames: "Carom billiards" by billclub, Wikimedia Commons, CC BY 3.0 (degraded copies)', fontsize=7, color="gray")
    out = args.input / f"fig_verifier_map_tau{args.tau}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
