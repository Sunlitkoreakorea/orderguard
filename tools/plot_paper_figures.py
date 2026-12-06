"""Report-size versions of the two source-quality figures (presentation only; no new numbers).

Reads the same summary.json files as plot_carom_quality.py and plot_verifier_study.py and draws
them 6.5 inches wide with 8 pt Times lettering, so the text stays readable in a double-spaced
MLA report. The long titles of the working figures are left out: what a cell means is in a short
key under the panels, the rest belongs in the caption.

  trust-study/quality/fig_quality_map_paper.png      share certified and wrong-order certifications
  trust-study/verifier/fig_verifier_map_paper.png    frozen tracker -> + learned verifier -> + no-gap rule
  trust-study/verifier/fig_quality_verifier_paper.png  both in one figure (cell colour = wrong-order
                                                     certifications of the frozen tracker), to save space

Usage: python tools/plot_paper_figures.py [--no-key]
  --no-key leaves out the explanatory lines under the panels (files get the suffix _nokey), for a
  report whose caption explains the cells in the author's own words.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TS = ROOT / "trust-study"
RES = ("1080p", "720p", "480p", "360p")
CRFS = (18, 28, 38)
PANELS = (("short", "short exposure (the real frames)"), ("long", "long exposure (frames averaged over each interval)"))
TAU = "0.9"
CREDIT = 'Frames: "Carom billiards" by billclub, Wikimedia Commons, CC BY 3.0 (degraded copies).'
WIDTH = 6.5
GREEN, RED = "#1b7837", "#b2182b"
KEY = True                  # False: no explanatory lines under the panels (--no-key)


def style() -> None:
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.linewidth": 0.6,
                         "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})


def panel_axes(fig, bottom: float, height: float, right: float = 0.985) -> list:
    """Two side-by-side grids; resolution labels only on the left one."""
    left, gap = 0.075, 0.025
    w = (right - left - gap) / 2
    return [fig.add_axes([left + i * (w + gap), bottom, w, height]) for i in range(2)]


def dress(ax, title: str, first: bool) -> None:
    ax.set_xlim(-0.5, len(CRFS) - 0.5)
    ax.set_ylim(len(RES) - 0.5, -0.5)
    ax.set_xticks(range(len(CRFS)), [f"CRF {c}" for c in CRFS])
    ax.set_yticks(range(len(RES)), RES if first else [""] * len(RES))
    ax.set_xlabel("H.264 compression (higher CRF = stronger)", labelpad=2)
    ax.set_title(title, pad=3)
    ax.tick_params(length=0, pad=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)


def footer(fig, key_lines: list[str], y0: float, step: float) -> None:
    key_lines = key_lines if KEY else []
    for i, line in enumerate(key_lines):
        fig.text(0.075, y0 - i * step, line, fontsize=7.3)
    fig.text(0.075, y0 - len(key_lines) * step - 0.004, CREDIT, fontsize=6.5, color="0.35")


def save(fig, folder: str, name: str) -> Path:
    out = TS / folder / f"{name}{'' if KEY else '_nokey'}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def quality_figure() -> Path:
    data = json.loads((TS / "quality" / "summary.json").read_text(encoding="utf-8"))
    conds = data["conditions"]
    fig = plt.figure(figsize=(WIDTH, 2.95))
    axes = panel_axes(fig, bottom=0.30, height=0.60, right=0.90)
    for ax, (exposure, title) in zip(axes, PANELS):
        cov = np.array([[100 * conds[f"{r} crf{c} {exposure}"]["coverage"] for c in CRFS] for r in RES])
        im = ax.imshow(cov, cmap="Blues", vmin=0, vmax=70, aspect="auto")
        for i, r in enumerate(RES):
            for j, c in enumerate(CRFS):
                wrong = conds[f"{r} crf{c} {exposure}"]["reverse"]
                dark = cov[i, j] > 35
                ax.text(j, i - 0.17, f"{cov[i, j]:.0f}%", ha="center", va="center", color="white" if dark else "black")
                ax.text(j, i + 0.2, f"{wrong} wrong", ha="center", va="center", fontweight="bold" if wrong else "normal",
                        color=("white" if dark else "black") if not wrong else ("#ffd7d2" if dark else RED))
                if wrong:
                    ax.add_patch(Rectangle((j - 0.46, i - 0.45), 0.92, 0.90, fill=False, ec=RED, lw=1.1))
        dress(ax, title, ax is axes[0])
    cax = fig.add_axes([0.915, 0.30, 0.014, 0.60])
    fig.colorbar(im, cax=cax).set_label("% of 5100 cases certified", labelpad=3)
    cax.tick_params(length=2, pad=2)
    base = data["original_frames"]
    footer(fig, ["Cell: share of the 5100 cases the input-only check certified, and how many of them it certified in the wrong order "
                 "(red outline: at least one).",
                 f"Original frames: {100 * base['certified'] / base['cases']:.0f}% certified, {base['reverse']} wrong."], 0.118, 0.042)
    return save(fig, "quality", "fig_quality_map_paper")


def steps(conds: dict, key: str) -> tuple[dict, dict, dict]:
    s = conds[key]
    return s["frozen"], s[f"verifier_tau{TAU}"], s[f"verifier_tau{TAU}_no_gap"]


def verifier_cells(ax, conds: dict, exposure: str, shade, ink=None) -> None:
    """One grid: per cell 'wrong a -> b -> c' and '% certified a -> b -> c'; `shade` gives the cell colour,
    `ink` the colour of the top line (default: green if the last step has no wrong certification, else red)."""
    for i, r in enumerate(RES):
        for j, c in enumerate(CRFS):
            f, v, g = steps(conds, f"{r} crf{c} {exposure}")
            ax.add_patch(Rectangle((j - 0.48, i - 0.47), 0.96, 0.94, color=shade(f, v, g), lw=0))
            ax.text(j, i - 0.17, f"{f['reverse']} → {v['reverse']} → {g['reverse']}", ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=ink or (GREEN if g["reverse"] == 0 else RED))
            pct = [round(100 * x["certified"] / x["cases"]) for x in (f, v, g)]
            ax.text(j, i + 0.2, f"{pct[0]} → {pct[1]} → {pct[2]}%", ha="center", va="center", fontsize=7.5)


def verifier_key(conds: dict) -> list[str]:
    f, v, g = steps(conds, "original frames")
    return ["Top line of a cell: wrong-order certifications with the frozen tracker → with the learned ball verifier "
            f"(threshold {TAU}) → verifier + no-gap rule.",
            "Bottom line: share of the 5100 cases certified at the same three steps. "
            f"Original frames: wrong {f['reverse']} → {v['reverse']} → {g['reverse']}."]


def verifier_figure() -> Path:
    conds = json.loads((TS / "verifier" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    fig = plt.figure(figsize=(WIDTH, 3.05))
    axes = panel_axes(fig, bottom=0.305, height=0.60)
    for ax, (exposure, title) in zip(axes, PANELS):
        verifier_cells(ax, conds, exposure, lambda f, v, g: "#d9f0d3" if g["reverse"] == 0 else "#fddbc7")
        dress(ax, title, ax is axes[0])
    footer(fig, verifier_key(conds) + ["Green cell: no wrong-order certification at the last step. Held-out camera shots."], 0.155, 0.040)
    return save(fig, "verifier", "fig_verifier_map_paper")


def combined_figure() -> Path:
    """The verifier grid with each cell shaded by the frozen tracker's wrong-order certifications:
    the failure of the plain check (the quality figure's message) and what the verifier changes, in one figure."""
    conds = json.loads((TS / "verifier" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    quality = json.loads((TS / "quality" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    for key, s in conds.items():                                   # the two studies must agree on the frozen tracker
        if key in quality and (s["frozen"]["reverse"], s["frozen"]["certified"]) != (quality[key]["reverse"], quality[key]["certified"]):
            raise RuntimeError(f"frozen-tracker numbers differ between the two studies for {key}")
    top = max(steps(conds, f"{r} crf{c} {e}")[0]["reverse"] for r in RES for c in CRFS for e, _ in PANELS)
    norm, cmap = PowerNorm(0.5, vmin=0, vmax=top), plt.get_cmap("OrRd")
    shade = lambda f, v, g: cmap(0.62 * norm(f["reverse"]))  # noqa: E731  (kept light so the lettering stays readable)
    fig = plt.figure(figsize=(WIDTH, 3.05))
    axes = panel_axes(fig, bottom=0.305, height=0.60, right=0.90)
    for ax, (exposure, title) in zip(axes, PANELS):
        verifier_cells(ax, conds, exposure, shade, ink="black")      # green on orange is hard to read
        dress(ax, title, ax is axes[0])
    cax = fig.add_axes([0.915, 0.305, 0.014, 0.60])
    ticks = [t for t in (0, 5, 20, 50, 100, top) if t <= top]
    grad = np.array([[cmap(0.62 * x)] for x in np.linspace(1, 0, 256)])
    cax.imshow(grad, aspect="auto", extent=(0, 1, 0, 1))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([float(norm(t)) for t in ticks], [str(t) for t in ticks])
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("wrong-order certifications, frozen tracker", labelpad=3)
    cax.tick_params(length=2, pad=2)
    footer(fig, verifier_key(conds) + ["Cell colour: the first number. Held-out camera shots."], 0.155, 0.040)
    return save(fig, "verifier", "fig_quality_verifier_paper")


def main() -> None:
    global KEY
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-key", action="store_true")
    KEY = not ap.parse_args().no_key
    style()
    for make in (quality_figure, verifier_figure, combined_figure):
        print(make())


if __name__ == "__main__":
    main()
