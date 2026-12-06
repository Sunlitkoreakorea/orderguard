"""Report figures for a trust-study split (presentation only; numbers come from records).

Written after the holdout was frozen, so it is kept out of the frozen analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_trust_study import NEURAL, load, predicted_certification  # noqa: E402

LABELS = {"constant_velocity": "constant velocity", "smooth_acceleration": "smooth acceleration",
          "abrupt_velocity_change": "abrupt change", "stress_strong_change": "stress (3-6x change)"}
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")
GAP_TICKS = [2, 5, 10, 20, 40, 80]


def gap_axis(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks(GAP_TICKS)
    ax.xaxis.set_major_formatter(PLAIN)
    ax.xaxis.set_minor_formatter(NullFormatter())


def certified(row: dict, tier: str) -> bool:
    return row[tier]["order"] in ("red_first", "blue_first")


def directional_gap(directory: Path, rows: list[dict]) -> None:
    """Shown gap measured in the true direction: below zero means the order was reversed."""
    measured = [r for r in rows if r["method"] in NEURAL and r["output"]["measured"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, flag, title in ((axes[0], True, "Tier 1 certified from recorded frames"),
                            (axes[1], False, "not certified (order not fixed by recorded frames)")):
        for family, marker in zip(LABELS, "o^sD"):
            pts = [r for r in measured if certified(r, "tier1") == flag and r["family"] == family]
            if not pts:
                continue
            x = [abs(r["true_gap_ms"]) for r in pts]
            y = [r["output"]["gap_ms"] * np.sign(r["true_gap_ms"]) for r in pts]
            colors = ["tab:red" if v < 0 else "tab:blue" for v in y]
            ax.scatter(x, y, c=colors, marker=marker, s=16, alpha=.55, label=LABELS[family])
        ax.axhline(0, color="black", lw=.8)
        lim = np.array([2, 80])
        ax.plot(lim, lim, ":", color="gray", lw=.8)
        gap_axis(ax)
        ax.set_yscale("symlog", linthresh=2)
        ax.yaxis.set_major_formatter(PLAIN)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("true gap between the two events (ms)")
    axes[0].set_ylabel("gap shown by RIFE / IFRNet output (ms)\n(< 0 = reversed order)")
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(directory / "fig_shown_gap_direction.png", dpi=170)
    plt.close(fig)


def coverage_by_rate(directory: Path, rows: list[dict], scenes: dict) -> None:
    inputs = {(r["seed"], r["stride"]): r for r in rows}.values()
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for stride, color in zip((2, 4, 8), ("tab:green", "tab:orange", "tab:purple")):
        members = sorted((r for r in inputs if r["stride"] == stride), key=lambda r: abs(r["true_gap_ms"]))
        if not members:
            continue
        gaps = np.array([abs(r["true_gap_ms"]) for r in members])
        edges = np.geomspace(2, 80, 9)
        centers, observed, predicted = [], [], []
        for lo, hi in zip(edges, edges[1:]):
            sel = [r for r, g in zip(members, gaps) if lo <= g < hi]
            if sel:
                centers.append(np.sqrt(lo * hi))
                observed.append(np.mean([certified(r, "tier1") for r in sel]))
                predicted.append(np.mean([predicted_certification(r, scenes[r["seed"]]) for r in sel]))
        fps = 240 // stride
        ax.plot(centers, observed, "o-", color=color, label=f"{fps} fps input: observed")
        ax.plot(centers, predicted, ":", color=color, label=f"{fps} fps input: predicted")
        ax.axvline(1000 / fps, color=color, lw=.6, alpha=.5)
    gap_axis(ax)
    ax.set_xlabel("true gap between the two events (ms); vertical lines = input frame interval")
    ax.set_ylabel("share certified by Tier 1")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "fig_coverage_by_rate.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.input)
    scenes = {s["seed"]: s for s in json.loads((args.input / "scenes.json").read_text(encoding="utf-8"))}
    directional_gap(args.input, rows)
    coverage_by_rate(args.input, rows, scenes)
    print("figures written to", args.input)


if __name__ == "__main__":
    main()
