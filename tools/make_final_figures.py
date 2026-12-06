"""The four figures chosen for the report, in one vocabulary and one colour scheme (presentation only;
every number is read from the frozen records and summary files).

  words    kept frame / separating frame / reversed order / re-timing
  colours  orange and purple = the two events; red = an error; green outline = a kept frame;
           blue = cases with a separating frame; everything else grey

The figures carry labels and legends only. What a line or a cell means is left to the caption.

  fig1_concept.png            this script; panel (c) is drawn from the frozen records of synthetic scene 5067
  fig1_concept_schematic.png  this script; the earlier version with a schematic panel (c)
  fig2_recordings.png         this script
  fig3_collision_retiming.png python tools/plot_order_aware.py --work <temp folder> --paper   (runs RIFE once)
  fig4_quality_verifier.png   this script

Output folder: trust-study/report-figures/ of the report folder (project_files.report_path).  Usage: python tools/make_final_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import plot_paper_figures as pp  # noqa: E402
import plot_report_figures as pr  # noqa: E402
from project_files import read_jsonl, report_path  # noqa: E402

OUT = report_path("trust-study/report-figures")
WIDTH = pr.WIDTH
EVENT = {"A": pr.ORANGE, "B": pr.PURPLE}
BLUE, RED, GREEN = pr.BLUE, pr.RED, pr.GREEN


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return pr.save(fig, OUT / name)


# ---------------------------------------------------------------- figure 1: the rule and the evaluation design

def reversed_scene(seed: int = 5067, stride: int = 8) -> dict:
    """One synthetic input on which all three models showed the reversed order (read from the frozen records):
    the recorded motion, the straight motion through the same kept frames, and where each model's output crosses."""
    import math
    import run_trust_study as rts
    from trust_guard import PIXEL_MARGIN
    ts = ROOT / "trust-study"
    scene = next(s for s in json.loads((ts / "holdout" / "scenes.json").read_text(encoding="utf-8")) if s["seed"] == seed)
    rows = read_jsonl(ts / "holdout" / "records_shard0.jsonl", ts / "holdout" / "records_shard1.jsonl", ts / "models-holdout" / "records_shard0.jsonl")
    rows = {r["method"]: r for r in rows if r["seed"] == seed and r["stride"] == stride and r["method"].startswith("neural")}
    assert len(rows) == 3 and all(r["tier1"]["order"] == "not_certified" and r["output_correct"] is False for r in rows.values())
    step = stride / rts.FPS
    motion = {c: rts.Motion(**scene["motions"][c]) for c in ("red", "blue")}

    def real(c: str, t: float) -> float:
        return rts.progress_at(t, scene["family"], motion[c])

    first, second = sorted(motion, key=lambda c: motion[c].crossing)       # A = the event that really happens first
    lo = math.floor(motion[first].crossing / step) * step
    hi = lo + step
    assert lo < motion[second].crossing < hi                               # both crossings lie between the same two kept frames
    straight_cross = {c: lo + step * -real(c, lo) / (real(c, hi) - real(c, lo)) for c in motion}
    assert straight_cross[second] < straight_cross[first]                    # the straight motion crosses in the other order

    def straight(c: str, t: float) -> float:
        return real(c, t) if not lo < t < hi else real(c, lo) + (real(c, hi) - real(c, lo)) * (t - lo) / step

    # the straight motion is another world with the same kept frames: draw its kept frames and compare them with the recorded inputs
    from describe_order_ambiguity import render_with
    kept = [rts.sha256_array(f) for f in render_with(scene, lambda s, c, t: straight(c, t), range(0, rts.FRAMES, stride))]
    assert kept == rows["neural_rife_v46"]["input_sha256"]
    name = {first: "A", second: "B"}
    return {"seed": seed, "lo": lo, "hi": hi, "margin": PIXEL_MARGIN, "name": name, "real": real, "straight": straight,
            "real_cross": {name[c]: motion[c].crossing for c in motion}, "straight_cross": {name[c]: straight_cross[c] for c in motion},
            "models": {label: {name[c]: rows[key]["output"][c]["crossing_s"] for c in motion}
                       for label, key in (("RIFE", "neural_rife_v46"), ("IFRNet", "neural_ifrnet_gopro"), ("CAIN", "neural_cain"))}}


def scene_panel(ax, d: dict) -> None:
    """Panel (c) from a real record: the motion between two kept frames, the straight motion through the same frames, and the model outputs."""
    ms = 1000.0
    lo, hi = d["lo"], d["hi"]
    colour = {c: EVENT[n] for c, n in d["name"].items()}
    rows = {"kept": 38.4, "real": 32.8, "other": 27.2, "models": 21.6}       # strip above the curves: what is known about the crossing times
    top = 17.4                                                               # the curves live below this height
    ax.axhspan(-d["margin"], d["margin"], color="0.90", lw=0)
    ax.axhline(0, color="k", lw=0.6)
    for t in (lo, hi):
        ax.plot([t * ms, t * ms], [-27, top], color="0.75", lw=0.6, zorder=0)
    ax.plot([lo * ms - 4.4, hi * ms + 6.4], [top, top], color="0.8", lw=0.5)
    for c, n in d["name"].items():
        y = rows["kept"] + (1.15 if n == "A" else -1.15)                     # the kept frames only say: somewhere between these two frames
        ax.plot([lo * ms + 0.35, hi * ms - 0.35], [y, y], color=colour[c], lw=2.0, solid_capstyle="butt", zorder=4)
        t = np.linspace(lo - 0.0035, hi + 0.003, 600)
        inside = np.linspace(lo, hi, 200)
        ax.plot(inside * ms, [d["straight"](c, x) for x in inside], color=colour[c], lw=0.9, ls=(0, (3, 2)))
        ax.plot(t * ms, [d["real"](c, x) for x in t], color=colour[c], lw=1.8, alpha=0.55, solid_capstyle="round")
        ax.plot([lo * ms, hi * ms], [d["real"](c, lo), d["real"](c, hi)], "s", color=colour[c], mec="k", mew=0.5, ms=4.6, zorder=5)
        ax.text(hi * ms + 3.7, d["real"](c, hi + 0.003) + (-1.2 if n == "A" else 0.6), n, color=colour[c], fontweight="bold", va="center")
        for row, x in (("real", d["real_cross"][n]), ("other", d["straight_cross"][n])):
            ax.plot([x * ms, x * ms], [0, rows[row]], color=colour[c], lw=0.5, ls=(0, (1, 1.5)), zorder=1)
            ax.plot(x * ms, rows[row], marker="|", ms=7, mew=1.6, color=colour[c], zorder=6)
        for out in d["models"].values():
            ax.plot(out[n] * ms, rows["models"], marker="|", ms=7, mew=1.1, color=colour[c], zorder=6)
    for row, label in (("kept", "kept"), ("real", "real motion"), ("other", "the other motion"), ("models", "RIFE, IFRNet, CAIN")):
        ax.text(lo * ms - 3.9, rows[row], label, fontsize=6.5, va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6) if row == "kept" else None, zorder=7)
    ax.set_xlim(lo * ms - 4.4, hi * ms + 6.4)
    ax.set_ylim(-27, 42.0)
    ax.set_xticks([200, 210, 220, 230])
    ax.set_yticks([-20, -10, 0, 10])
    ax.set_xlabel(f"ms (frames at {lo * ms:.0f} and {hi * ms:.0f} are kept)", labelpad=1.5)
    ax.set_title(f"(c) no separating frame: scene {d['seed']}", loc="left", pad=3, fontsize=8)
    pr.tidy(ax)
    ax.spines["left"].set_bounds(-27, top)


def concept(real_scene: bool = True, filename: str = "fig1_concept.png") -> Path:
    fig = plt.figure(figsize=(WIDTH, 3.2))

    ax = fig.add_axes([0.012, 0.47, 0.27, 0.44])                   # (a) what one kept frame shows
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    for name, y, line, ball, note in (("A", 4.35, 4.5, 6.7, "past its line"), ("B", 1.75, 6.3, 3.7, "not yet at its line")):
        ax.annotate("", xy=(9.8, y), xytext=(1.0, y), arrowprops=dict(arrowstyle="->", color="0.55", lw=0.8))
        ax.plot([line, line], [y - 0.95, y + 0.95], color=EVENT[name], lw=1.3, ls=(0, (3, 2)))
        ax.plot(ball, y, "o", color=EVENT[name], mec="k", mew=0.5, ms=9.5, zorder=3)
        ax.text(0.2, y, name, color=EVENT[name], fontweight="bold", va="center")
        ax.text(ball, y - 1.05, note, fontsize=7.3, ha="center", va="center")
    ax.set_title("(a) one kept frame", loc="left", pad=3, fontsize=8, x=0.03)

    kept = (0, 4, 8)
    margin = 4.0
    panels = (
        ("(b) a separating frame exists", 4,
         {"A": [(0, -17), (4, 13), (8, 25)], "B": [(0, -29), (4, -12), (8, 15)]},
         {"A": [(0, -17), (2.1, -7), (3.2, 6), (4, 13), (8, 25)], "B": [(0, -29), (4, -12), (5.5, -4), (6.5, 6), (8, 15)]},
         {"A": [(0, -17), (0.9, 5), (4, 13)], "B": [(4, -12), (7.4, -6), (8, 15)]},
         {"A": (0, 4), "B": (4, 8)}),
        ("(c) no separating frame", None,
         {"A": [(0, -27), (4, -10), (8, 17)], "B": [(0, -33), (4, -16), (8, 11)]},
         {"A": [(0, -27), (4, -10), (5.0, -3), (5.7, 5), (8, 17)], "B": [(0, -33), (4, -16), (6.2, -4), (7.0, 4), (8, 11)]},
         {"A": [(4, -10), (7.3, -3), (8, 17)], "B": [(4, -16), (4.9, 3), (8, 11)]},
         {"A": (4, 8), "B": (4, 8)}),
    )
    for i, (title, separating, squares, real, other, crossing) in enumerate(panels):
        if real_scene and i == 1:                                    # (c) from the frozen records instead of a schematic
            scene_panel(fig.add_axes([0.70, 0.47, 0.288, 0.44]), reversed_scene())
            continue
        ax = fig.add_axes([0.355, 0.47, 0.275, 0.44] if real_scene else [0.36 + i * 0.325, 0.47, 0.295, 0.44])
        ax.axhspan(-margin, margin, color="0.90", lw=0)
        ax.axhline(0, color="k", lw=0.6)
        for t in kept:
            ax.axvline(t, color="k" if t == separating else "0.75", lw=1.1 if t == separating else 0.6, zorder=0)
        for name in ("A", "B"):
            ax.plot(*zip(*other[name]), color=EVENT[name], lw=0.9, ls=(0, (3, 2)))
            ax.plot(*zip(*real[name]), color=EVENT[name], lw=1.8, alpha=0.55, solid_capstyle="round")
            ax.plot(*zip(*squares[name]), "s", color=EVENT[name], mec="k", mew=0.5, ms=4.6, zorder=5)
            lo, hi = crossing[name]
            y = {"A": 1.6, "B": -1.6}[name] if crossing["A"] == crossing["B"] else 0
            ax.plot([lo + 0.12, hi - 0.12], [y, y], color=EVENT[name], lw=3.0, solid_capstyle="butt", zorder=4)
            ax.text(8.25, squares[name][-1][1] + (0.6 if name == "A" else -0.6), name, color=EVENT[name], fontweight="bold", va="center")
        if separating is not None:
            ax.text(separating + 0.15, -37.5, "separating frame", fontsize=7.3, va="center")
        ax.text(-0.33, margin + 1.0, "margin", fontsize=6.5, color="0.35")
        ax.set_xlim(-0.4, 8.8)
        ax.set_ylim(-42, 31)
        ax.set_xticks(range(9), [str(t) if t in kept else "" for t in range(9)])
        ax.set_xlabel("frame (0, 4 and 8 are kept)", labelpad=1.5)
        if i == 0:
            ax.set_ylabel("px past its line", labelpad=2.5)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, loc="left", pad=3, fontsize=8)
        pr.tidy(ax)
    handles = [Line2D([], [], marker="s", ls="", color="0.5", mec="k", mew=0.5, ms=4.6), Line2D([], [], color="0.5", lw=1.8, alpha=0.55),
               Line2D([], [], color="0.5", lw=0.9, ls=(0, (3, 2))), Line2D([], [], color="0.5", lw=3.0)]
    labels = ["kept frame", "real motion", "another motion through the same kept frames", "interval that contains the crossing"]
    if real_scene:
        handles.append(Line2D([], [], marker="|", ls="", color="0.4", ms=7, mew=1.6))
        labels = ["kept frame", "real motion", "another motion, same kept frames", "interval with the crossing", "time the line is crossed"]
    fig.legend(handles=handles, labels=labels, loc="center", bbox_to_anchor=(0.5, 0.335), ncol=len(labels), fontsize=7.3 if not real_scene else 6.9,
               frameon=False, handlelength=2.0 if not real_scene else 1.6, columnspacing=1.3 if not real_scene else 0.9, handletextpad=0.5)

    ax = fig.add_axes([0.012, 0.015, 0.976, 0.25])                 # (d) evaluation by thinning a real video
    ax.set_xlim(-4.6, 19.6)
    ax.set_ylim(-0.75, 2.95)
    ax.axis("off")
    size = 0.46

    def frame(x, y, kind):
        look = {"real": dict(facecolor="0.6", edgecolor="k", lw=0.5), "kept": dict(facecolor="0.25", edgecolor=GREEN, lw=1.4),
                "absent": dict(facecolor="none", edgecolor="0.75", lw=0.5, ls=":"),
                "generated": dict(facecolor="white", edgecolor="0.35", lw=0.6, hatch="////")}[kind]
        ax.add_patch(Rectangle((x - size / 2, y - size * 0.45), size, size * 0.9, **look))
    for y, label in ((2, "real video"), (1, "kept frames"), (0, "model output")):
        ax.text(-0.7, y, label, ha="right", va="center")
    for t in range(13):
        keep = t % 4 == 0
        frame(t, 2, "real")
        frame(t, 1, "kept" if keep else "absent")
        frame(t, 0, "kept" if keep else "generated")
    for t in (5, 6, 7):
        ax.annotate("", xy=(t, 0.27), xytext=(t, 1.75), arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.6))
    for y, kind, label in ((2, "real", "real frame"), (1, "kept", "kept frame"), (0, "generated", "generated frame")):
        frame(13.7, y, kind)
        ax.text(14.25, y, label, va="center", fontsize=7.3)
    ax.annotate("", xy=(17.0, 0.35), xytext=(17.0, 1.65), arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.6))
    ax.text(17.3, 1.0, "compared", va="center", fontsize=7.3)
    ax.text(-4.6, 2.78, "(d) evaluation: every k-th frame of a real video is kept (here k = 4)", fontsize=8, va="center")
    return save(fig, filename)


def concept_schematic() -> Path:
    """The earlier version of figure 1, with panel (c) drawn as a schematic."""
    return concept(real_scene=False, filename="fig1_concept_schematic.png")


# ---------------------------------------------------------------- figure 2: three recordings

def recordings() -> Path:
    fig = plt.figure(figsize=(WIDTH, 2.75))
    units = ("slow-motion frames", "30 fps frames", "30 fps frames")
    for i, ((title, true, shown, cert, flag), unit) in enumerate(zip(pr._recording_points(), units)):
        ax = fig.add_axes([0.075 + i * 0.315, 0.235, 0.275, 0.66])
        top = float(np.ceil(max(true.max(), np.quantile(shown, 0.995)) + 0.5))
        low = float(np.floor(min(shown.min(), -1) - 0.5))
        ax.plot([0, top], [0, top], ":", color="0.5", lw=0.7, zorder=1)
        ax.axhline(0, color="k", lw=0.6, zorder=1)
        ax.axhspan(low, 0, color="#fbe9e7", lw=0, zorder=0)
        ok = np.flatnonzero(flag == 0)                             # the two kinds are drawn in mixed order, so that
        np.random.default_rng(0).shuffle(ok)                       # neither hides the other where they overlap
        face = np.where(cert[ok, None], matplotlib.colors.to_rgba(BLUE, 0.40), (0, 0, 0, 0))
        edge = np.where(cert[ok, None], (0, 0, 0, 0), matplotlib.colors.to_rgba("0.40", 0.9))
        ax.scatter(true[ok], shown[ok], s=np.where(cert[ok], 4.5, 5.5), facecolors=face, edgecolors=edge,
                   linewidths=np.where(cert[ok], 0.0, 0.45), zorder=2)
        sel = flag == 2
        ax.scatter(true[sel], shown[sel], s=16, marker="+", color="0.3", linewidths=0.7, zorder=4)
        sel = ~cert & (flag == 1)
        ax.scatter(true[sel], shown[sel], s=17, marker="x", color=RED, linewidths=0.9, zorder=5)
        sel = cert & (flag == 1)
        ax.scatter(true[sel], shown[sel], s=30, marker="X", color="k", zorder=6)
        ax.set_xlim(0, top)
        ax.set_ylim(low, top + 0.24 * (top - low))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.set_xlabel(f"true gap ({unit})", labelpad=1.5)
        if i == 0:
            ax.set_ylabel("gap shown by RIFE (frames)", labelpad=1)
        ax.text(0.03, 0.97, f"separating frame: {int((cert & (flag == 1)).sum())} of {int(cert.sum()):,} reversed\n"
                            f"none: {int((~cert & (flag == 1)).sum())} of {int((~cert).sum()):,} reversed",
                transform=ax.transAxes, va="top", fontsize=7.3, linespacing=1.25)
        ax.text(0.97, 0.035, "reversed order", transform=ax.transAxes, ha="right", fontsize=6.8, color=RED)
        pr.panel_title(ax, title)
        pr.tidy(ax)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=3.2, alpha=0.6),
                        Line2D([], [], marker="o", ls="", mfc="none", mec="0.40", mew=0.5, ms=3.2),
                        Line2D([], [], marker="x", ls="", color=RED, ms=4.5, mew=0.9),
                        Line2D([], [], marker="+", ls="", color="0.3", ms=5, mew=0.7), Line2D([], [], color="0.5", lw=0.7, ls=":")],
               labels=["separating frame", "no separating frame", "reversed order", "tracking failure", "shown gap = true gap"],
               loc="lower center", bbox_to_anchor=(0.53, -0.005), ncol=5, fontsize=7.3, frameon=False, columnspacing=1.6, handletextpad=0.4)
    return save(fig, "fig2_recordings.png")


# ---------------------------------------------------------------- figure 4: source quality and the learned verifier

def quality_verifier() -> Path:
    conds = json.loads((pp.TS / "verifier" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    quality = json.loads((pp.TS / "quality" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    for key, s in conds.items():                                   # the two studies must agree on the plain colour tracker
        if key in quality and (s["frozen"]["reverse"], s["frozen"]["certified"]) != (quality[key]["reverse"], quality[key]["certified"]):
            raise RuntimeError(f"colour-tracker numbers differ between the two studies for {key}")
    top = max(pp.steps(conds, f"{r} crf{c} {e}")[0]["reverse"] for r in pp.RES for c in pp.CRFS for e, _ in pp.PANELS)
    norm, cmap = PowerNorm(0.5, vmin=0, vmax=top), plt.get_cmap("Reds")
    shade = lambda f, v, g: cmap(0.55 * norm(f["reverse"]))  # noqa: E731  (kept light so the lettering stays readable)
    fig = plt.figure(figsize=(WIDTH, 2.8))
    axes = pp.panel_axes(fig, bottom=0.25, height=0.655, right=0.90)
    for ax, (exposure, title) in zip(axes, pp.PANELS):
        pp.verifier_cells(ax, conds, exposure, shade, ink="black")
        pp.dress(ax, title, ax is axes[0])
    cax = fig.add_axes([0.915, 0.25, 0.014, 0.655])
    ticks = [t for t in (0, 5, 20, 50, 100, top) if t <= top]
    cax.imshow(np.array([[cmap(0.55 * x)] for x in np.linspace(1, 0, 256)]), aspect="auto", extent=(0, 1, 0, 1))
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([float(norm(t)) for t in ticks], [str(t) for t in ticks])
    cax.yaxis.set_label_position("right")
    cax.set_ylabel("false separating frames, colour tracker", labelpad=3)
    cax.tick_params(length=2, pad=2)
    fig.legend(handles=[Patch(facecolor="none", edgecolor="none")] * 2,
               labels=["bold: false separating frames   below: cases with a separating frame (%)",
                       "steps: colour tracker → + learned ball verifier → + no-gap rule"],
               loc="lower left", bbox_to_anchor=(0.075, 0.045), ncol=1, fontsize=7.3, frameon=False, handlelength=0, handletextpad=0,
               labelspacing=0.3, borderpad=0, borderaxespad=0)
    fig.text(0.075, 0.012, pp.CREDIT, fontsize=6.5, color="0.35")
    return save(fig, "fig4_quality_verifier.png")


# ---------------------------------------------------------------- figure 5: how the check would be used

def decision_flow() -> Path:
    """Schematic for the deployment section: from the kept frames to 'order established' or 'order not
    established'. The two small cost notes are read from the records (tracking time per frame at the four
    resolutions of the quality study; median time per frame in the evidence-frame review)."""
    quality = json.loads((pp.TS / "quality" / "summary.json").read_text(encoding="utf-8"))["conditions"]
    ms = [quality[f"{r} crf18 short"]["ms_per_frame"] for r in pp.RES]
    review = json.loads((pp.TS / "evidence-review" / "summary.json").read_text(encoding="utf-8"))["all"]["time_all"]["median_s"]

    fig = plt.figure(figsize=(WIDTH, 1.75))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 28.5)
    ax.axis("off")
    line, note = "0.25", "0.35"
    mid, half = 17.5, 3.6                                          # the upper row of steps
    low, low_half = 4.3, 2.8                                       # the 'not established' box

    def box(x0, x1, y, h, text, face="white", edge=line, lw=0.8, **kw):
        ax.add_patch(Rectangle((x0, y - h), x1 - x0, 2 * h, facecolor=face, edgecolor=edge, lw=lw, zorder=2))
        ax.text((x0 + x1) / 2, y, text, ha="center", va="center", linespacing=1.15, zorder=3, **kw)

    def arrow(start, end, label=None, at=None, **kw):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=line, lw=0.8, shrinkA=0, shrinkB=0,
                                                              mutation_scale=7), zorder=1)
        if label:
            ax.text(*at, label, fontsize=7.3, color=note, **kw)

    box(0.5, 11.0, mid, half, "\n\nkept frames")
    for i in range(3):                                             # the kept-frame squares of Fig. 1 (d)
        ax.add_patch(Rectangle((2.8 + i * 2.25, mid + 0.25), 1.4, 2.0, facecolor="0.25", edgecolor=GREEN, lw=1.2, zorder=3))
    box(14.5, 34.0, mid, half, "find both balls\nin every kept frame")
    ax.text(24.25, 25.9, "colour tracker + learned ball verifier + no-gap rule", fontsize=6.8, color=note, ha="center", va="center")
    whole = pp.TS / "tool-end-to-end" / "summary.json"             # the packaged check, timed with tracker and verifier together
    if whole.exists():
        ms = [d["all"]["verified"]["ms_per_recorded_frame"] for d in json.loads(whole.read_text(encoding="utf-8"))["datasets"].values()]
        cost = f"{min(ms):.0f} to {max(ms):.0f} ms per recorded frame"
    else:
        cost = f"(colour tracker alone: {min(ms):.0f} to {max(ms):.0f} ms per frame)"
    ax.text(24.25, 23.6, cost, fontsize=6.8, color=note, ha="center", va="center")
    cx, dx, dy = 45.5, 8.0, 5.2                                    # the question
    ax.add_patch(plt.Polygon([(cx - dx, mid), (cx, mid + dy), (cx + dx, mid), (cx, mid - dy)], facecolor="white", edgecolor=line, lw=0.8, zorder=2))
    ax.text(cx, mid, "separating\nframe?", ha="center", va="center", fontsize=7.6, linespacing=1.1, zorder=3)
    box(59.0, 77.0, mid, half, "a person checks\nthe separating frame")
    ax.text(68.0, 23.6, f"{review:.2f} s per frame (median)", fontsize=6.8, color=note, ha="center", va="center")
    box(84.5, 99.5, mid, half, "order\nestablished", face=matplotlib.colors.to_rgba(BLUE, 0.16), edge=BLUE, lw=1.2, fontweight="bold")
    box(33.5, 57.5, low, low_half, "order not established", face="0.92", edge="0.35", fontweight="bold")

    arrow((11.0, mid), (14.5, mid))
    arrow((34.0, mid), (cx - dx, mid))
    arrow((cx + dx, mid), (59.0, mid), "yes", (56.25, mid + 1.1), ha="center")
    arrow((77.0, mid), (84.5, mid), "confirmed", (80.75, mid + 1.1), ha="center")
    arrow((cx, mid - dy), (cx, low + low_half), "no", (cx + 1.0, 9.6), va="center")
    for x, end, label in ((21.0, 33.5, "a ball not found"), (68.0, 57.5, "rejected or unsure")):
        ax.plot([x, x], [mid - half, low], color=line, lw=0.8, zorder=1)
        arrow((x, low), (end, low), label, (x + 1.0, 9.6), va="center", ha="left")
    return save(fig, "fig5_decision_flow.png")


def main() -> None:
    pp.style()
    for make in (concept, concept_schematic, recordings, quality_verifier, decision_flow):
        print(make())


if __name__ == "__main__":
    main()
