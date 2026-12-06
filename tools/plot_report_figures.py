"""Report-size figures for the parts of the study that the first draft showed as small bar charts
(presentation only: every number is read from the frozen records and summary files).

  trust-study/fig_concept_paper.png              the recorded-frame rule and the thinning design (schematic)
  trust-study/holdout/fig_holdout_paper.png      synthetic holdout: when a separating frame exists; where outputs were wrong
  trust-study/fig_recordings_paper.png           three recordings: order shown by RIFE against the true order
  trust-study/order-aware/fig_retiming_results_paper.png   position error and paired outcomes of the re-timing step
  trust-study/fig_safeguards_paper.png           external replay under three tracking rules; the evidence-frame review

Same format as plot_paper_figures.py: 6.5 inches wide, 8 pt Times. Captions are left to the report.

Usage: python tools/plot_report_figures.py [concept holdout recordings retiming safeguards]
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import plot_paper_figures as pp  # noqa: E402
from project_files import read_jsonl as rows_of  # noqa: E402

TS = ROOT / "trust-study"
WIDTH = 6.5
BLUE, ORANGE, RED, GREEN, PURPLE = "#0072B2", "#D55E00", "#b2182b", "#1b7837", "#7b3294"
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, out: Path) -> Path:
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", pad=3, fontsize=8)


def tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, pad=2)


# ---------------------------------------------------------------- 1. concept

def _path(ax, pts, colour, **kw) -> None:
    ax.plot(*zip(*pts), color=colour, solid_capstyle="round", **kw)


def concept() -> Path:
    fig = plt.figure(figsize=(WIDTH, 3.5))
    kept = (0, 4, 8)
    margin = 4.0
    panels = (
        ("(a) a kept frame separates the two crossings",
         {"A": [(0, -17), (4, 13), (8, 25)], "B": [(0, -29), (4, -12), (8, 15)]},
         {"A": [(0, -17), (2.1, -7), (3.2, 6), (4, 13), (8, 25)], "B": [(0, -29), (4, -12), (5.5, -4), (6.5, 6), (8, 15)]},
         {"A": [[(0, -17), (0.9, 5), (4, 13)], [(0, -17), (3.5, -9), (4, 13)]],
          "B": [[(4, -12), (4.7, 4), (8, 15)], [(4, -12), (7.5, -7), (8, 15)]]},
         {"A": (0, 4), "B": (4, 8)}),
        ("(b) no kept frame separates them",
         {"A": [(0, -27), (4, -10), (8, 17)], "B": [(0, -33), (4, -16), (8, 11)]},
         {"A": [(0, -27), (4, -10), (5.0, -3), (5.7, 5), (8, 17)], "B": [(0, -33), (4, -16), (6.2, -4), (7.0, 4), (8, 11)]},
         {"A": [[(4, -10), (7.3, -3), (8, 17)]], "B": [[(4, -16), (4.9, 3), (8, 11)]]},
         {"A": (4, 8), "B": (4, 8)}),
    )
    colour = {"A": ORANGE, "B": PURPLE}
    for i, (title, squares, real, others, crossing) in enumerate(panels):
        ax = fig.add_axes([0.075 + i * 0.485, 0.43, 0.425, 0.50])
        ax.axhspan(-margin, margin, color="0.90", lw=0)
        ax.axhline(0, color="k", lw=0.6)
        for t in kept:
            ax.axvline(t, color="0.75", lw=0.6, zorder=0)
        for name in ("A", "B"):
            for alt in others[name]:
                _path(ax, alt, colour[name], lw=0.9, ls=(0, (3, 2)), alpha=0.9)
            _path(ax, real[name], colour[name], lw=1.8, alpha=0.55)
            ax.plot(*zip(*squares[name]), "s", color=colour[name], mec="k", mew=0.5, ms=4.8, zorder=5)
            lo, hi = crossing[name]
            y = {"A": 1.6, "B": -1.6}[name] if crossing["A"] == crossing["B"] else 0
            ax.plot([lo + 0.12, hi - 0.12], [y, y], color=colour[name], lw=3.2, solid_capstyle="butt", zorder=4)
            ax.text(8.22, squares[name][-1][1] + (0.6 if name == "A" else -0.6), name, color=colour[name], fontweight="bold", va="center")
        ax.set_xlim(-0.4, 8.75)
        ax.set_ylim(-42, 31)
        ax.set_xticks(range(9), [str(t) if t in kept else "" for t in range(9)])
        ax.set_xlabel("frame of the real video (labelled frames are kept)", labelpad=1.5)
        if i == 0:
            ax.set_ylabel("px past the event's line", labelpad=1)
            ax.annotate("kept frame 4:\nA is past its line,\nB is not", xy=(4, 0.5), xytext=(4.25, -40), fontsize=7.3, va="bottom",
                        arrowprops=dict(arrowstyle="-", color="0.4", lw=0.5, shrinkB=14))
            ax.text(-0.25, 26.5, "A crosses between frames 0 and 4, B between 4 and 8", fontsize=7.3)
        else:
            ax.set_yticklabels([])
            ax.text(-0.25, 26.5, "both cross between frames 4 and 8: either order fits", fontsize=7.3)
        ax.text(-0.33, margin + 0.9, "margin", fontsize=6.5, color="0.35")
        panel_title(ax, title)
        tidy(ax)
    fig.legend(handles=[Line2D([], [], marker="s", ls="", color="0.5", mec="k", mew=0.5, ms=4.8),
                        Line2D([], [], color="0.5", lw=1.8, alpha=0.55), Line2D([], [], color="0.5", lw=0.9, ls=(0, (3, 2))),
                        Line2D([], [], color="0.5", lw=3.2)],
               labels=["position in a kept frame", "path in the real video", "another path through the same kept frames",
                       "where the crossing can lie"],
               loc="center", bbox_to_anchor=(0.52, 0.315), ncol=4, fontsize=7.3, frameon=False, handlelength=2.0, columnspacing=1.2)

    ax = fig.add_axes([0.075, 0.02, 0.91, 0.235])
    ax.set_xlim(-5.6, 20.4)
    ax.set_ylim(-0.75, 2.95)
    ax.axis("off")
    size = 0.44
    labels = ("real video (30 fps)", "kept: given to the model", "model output")
    for r, (y, label) in enumerate(zip((2, 1, 0), labels)):
        ax.text(-0.7, y, label, ha="right", va="center")
        for t in range(13):
            keep = t % 4 == 0
            if r == 0:
                face, edge, lw, hatch = "0.55", "k", 0.5, None
            elif r == 1:
                face, edge, lw, hatch = ("0.25", GREEN, 1.4, None) if keep else ("none", "0.75", 0.5, None)
            else:
                face, edge, lw, hatch = ("0.25", GREEN, 1.4, None) if keep else ("#fde0c5", ORANGE, 0.7, "////")
            ax.add_patch(Rectangle((t - size / 2, y - size / 2 * 0.9), size, size * 0.9, facecolor=face, edgecolor=edge, lw=lw,
                                   hatch=hatch, ls=":" if (r == 1 and not keep) else "-"))
    for t in (5, 6, 7):
        ax.annotate("", xy=(t, 0.26), xytext=(t, 1.76), arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.6))
    ax.text(13.0, 1.0, "generated frames are scored\nagainst the real frames\nthat were held out", va="center", fontsize=7.3)
    ax.text(13.0, 0.0, "kept frames stay unchanged", va="center", fontsize=7.3, color=GREEN)
    ax.text(-5.6, 2.78, "(c) evaluation: keep every k-th frame of an ordinary video (here k = 4) and let the model generate the rest",
            fontsize=8, va="center")
    return save(fig, TS / "fig_concept_paper.png")


# ---------------------------------------------------------------- 2. synthetic holdout

def holdout() -> Path:
    from analyze_trust_study import NEURAL, load, predicted_certification
    folder = TS / "holdout"
    rows = load(folder)
    scenes = {s["seed"]: s for s in json.loads((folder / "scenes.json").read_text(encoding="utf-8"))}
    certified = lambda r: r["tier1"]["order"] in ("red_first", "blue_first")  # noqa: E731
    fig = plt.figure(figsize=(WIDTH, 2.55))

    ax = fig.add_axes([0.075, 0.17, 0.40, 0.72])
    inputs = list({(r["seed"], r["stride"]): r for r in rows}.values())
    edges = np.geomspace(2, 80, 9)
    for stride, colour, marker in zip((2, 4, 8), (GREEN, BLUE, ORANGE), "o^s"):
        members = [r for r in inputs if r["stride"] == stride]
        gaps = np.array([abs(r["true_gap_ms"]) for r in members])
        centres, observed, predicted = [], [], []
        for lo, hi in zip(edges, edges[1:]):
            sel = [r for r, g in zip(members, gaps) if lo <= g < hi]
            if sel:
                centres.append(np.sqrt(lo * hi))
                observed.append(100 * np.mean([certified(r) for r in sel]))
                predicted.append(100 * np.mean([predicted_certification(r, scenes[r["seed"]]) for r in sel]))
        fps = 240 // stride
        ax.plot(centres, predicted, ":", color=colour, lw=1.0)
        ax.plot(centres, observed, "-", color=colour, lw=1.1, marker=marker, ms=3.4, label=f"{fps} fps input")
        ax.axvline(1000 / fps, color=colour, lw=0.5, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 40, 80])
    ax.xaxis.set_major_formatter(PLAIN)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-4, 104)
    ax.set_xlabel("true gap between the two events (ms)", labelpad=1.5)
    ax.set_ylabel("inputs with a separating frame (%)", labelpad=1)
    first = ax.legend(loc="upper left", fontsize=7.3, frameon=False, handlelength=2.2, borderaxespad=0.2, labelspacing=0.25)
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], color="0.4", lw=1.1), Line2D([], [], color="0.4", lw=1.0, ls=":"), Line2D([], [], color="0.4", lw=0.5)],
              labels=["observed", "predicted", "frame interval"], loc="lower right", fontsize=7.3, frameon=False,
              handlelength=2.2, borderaxespad=0.2, labelspacing=0.25)
    panel_title(ax, "(a) 360 synthetic inputs: when a recorded frame separates the events")
    tidy(ax)

    ax = fig.add_axes([0.655, 0.17, 0.335, 0.72])
    families = (("constant_velocity", "constant\nspeed"), ("smooth_acceleration", "smooth\nacceleration"),
                ("abrupt_velocity_change", "abrupt\nchange"), ("stress_strong_change", "strong\nchange"))
    strides = (2, 4, 8)
    ax.set_xlim(-0.5, len(strides) - 0.5)
    ax.set_ylim(len(families) - 0.5, -0.5)
    for i, (family, _) in enumerate(families):
        for j, stride in enumerate(strides):
            counts = []
            for method in NEURAL:
                sel = [r for r in rows if r["method"] == method and r["family"] == family and r["stride"] == stride
                       and not certified(r) and r["output"]["measured"]]
                counts.append((sum(r["output_correct"] is False for r in sel), len(sel)))
            bad = any(k for k, _ in counts)
            ax.add_patch(Rectangle((j - 0.48, i - 0.47), 0.96, 0.94, color="#fddbc7" if bad else "0.94", lw=0))
            for (k, n), dy, name in zip(counts, (-0.19, 0.2), ("RIFE", "IFRNet")):
                ax.text(j, i + dy, f"{name} {k} / {n}", ha="center", va="center", fontsize=7.5,
                        fontweight="bold" if k else "normal", color=RED if k else "k")
    ax.set_xticks(range(len(strides)), [f"{240 // s} fps" for s in strides])
    ax.set_yticks(range(len(families)), [label for _, label in families])
    ax.set_xlabel("input frame rate", labelpad=2)
    ax.tick_params(length=0, pad=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    panel_title(ax, "(b) wrong orders / readable outputs,\n      inputs without a separating frame")
    return save(fig, folder / "fig_holdout_paper.png")


# ---------------------------------------------------------------- 3. three recordings

def _recording_points() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """(title, true gap, shown gap, certified?, flag) per recording for RIFE; flag 0 = right, 1 = reversed, 2 = tracking failure."""
    out = []
    # as in analyze_real_cradle.py, inputs whose own track could not be read (tier 1 'unmeasurable', 15 cases) are left out
    cradle = [r for r in rows_of(TS / "real" / "records.jsonl") if r["method"] == "neural_rife_v46" and r["output_correct"] is not None
              and r["tier1"]["order"] != "unmeasurable"]
    out.append(("(a) Newton's cradle", np.array([r["true_gap_frames"] for r in cradle]), np.array([r["output"]["gap_frames"] for r in cradle]),
                np.array([r["tier1"]["order"] == "cause_first" for r in cradle]), np.array([int(not r["output_correct"]) for r in cradle])))
    lost = {(c["pair_id"], c["stride"], c["phase"]) for c in json.loads((TS / "carom" / "post_hoc_tracking.json").read_text(encoding="utf-8"))
            if c["method"] == "neural_rife_v46" and c["reading"] == "tracker_lost_ball"}
    carom = [r for r in rows_of(TS / "carom" / "records.jsonl") if r["method"] == "neural_rife_v46" and r["output_correct"] is not None]
    flag = [2 if (not r["output_correct"] and (r["pair_id"], r["stride"], r["phase"]) in lost) else int(not r["output_correct"]) for r in carom]
    out.append(("(b) carom match", np.array([r["true_gap_frames"] for r in carom]), np.array([r["output"]["gap_frames"] for r in carom]),
                np.array([r["tier1"]["order"] == "cause_first" for r in carom]), np.array(flag)))
    ext = [r for r in rows_of(TS / "external" / "records_interp.jsonl") if r["method"] == "neural_rife_v46" and r["output_correct"] is not None]
    out.append(("(c) overhead replay", np.array([r["true_gap_frames"] for r in ext]), np.array([r["output"]["gap_frames"] for r in ext]),
                np.array([r["tier1"]["order"] == "cause_first" for r in ext]), np.array([int(not r["output_correct"]) for r in ext])))
    return out


def recordings() -> Path:
    fig = plt.figure(figsize=(WIDTH, 2.75))
    data = _recording_points()
    for i, (title, true, shown, cert, flag) in enumerate(data):
        ax = fig.add_axes([0.075 + i * 0.315, 0.235, 0.275, 0.66])
        top = float(np.ceil(max(true.max(), np.quantile(shown, 0.995)) + 0.5))
        low = float(np.floor(min(shown.min(), -1) - 0.5))
        ax.plot([0, top], [0, top], ":", color="0.5", lw=0.7, zorder=1)
        ax.axhline(0, color="k", lw=0.6, zorder=1)
        ax.axhspan(low, 0, color="#fbe9e7", lw=0, zorder=0)
        sel = ~cert & (flag == 0)
        ax.scatter(true[sel], shown[sel], s=5, facecolors="none", edgecolors="0.55", linewidths=0.4, zorder=2)
        sel = cert & (flag == 0)
        ax.scatter(true[sel], shown[sel], s=4, color=BLUE, alpha=0.45, linewidths=0, zorder=3)
        sel = flag == 2
        ax.scatter(true[sel], shown[sel], s=16, marker="+", color="0.3", linewidths=0.7, zorder=4)
        sel = ~cert & (flag == 1)
        ax.scatter(true[sel], shown[sel], s=17, marker="x", color=RED, linewidths=0.9, zorder=5)
        sel = cert & (flag == 1)
        ax.scatter(true[sel], shown[sel], s=30, marker="X", color="k", zorder=6)
        ax.set_xlim(0, top)
        ax.set_ylim(low, top + 0.24 * (top - low))            # head room, so the counts do not sit on the points
        ax.set_xlabel("true gap (frames)", labelpad=1.5)
        if i == 0:
            ax.set_ylabel("gap shown by RIFE (frames)", labelpad=1)
        n_c, n_u = int(cert.sum()), int((~cert).sum())
        ax.text(0.03, 0.97, f"separating frame: {int((cert & (flag == 1)).sum())} of {n_c:,} reversed\n"
                            f"none: {int((~cert & (flag == 1)).sum())} of {n_u:,} reversed",
                transform=ax.transAxes, va="top", fontsize=7.3, linespacing=1.25, zorder=8,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=7))
        ax.text(0.97, 0.035, "reversed order", transform=ax.transAxes, ha="right", fontsize=6.8, color=RED)
        panel_title(ax, title)
        tidy(ax)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=3.2, alpha=0.7),
                        Line2D([], [], marker="o", ls="", mfc="none", mec="0.55", mew=0.5, ms=3.2),
                        Line2D([], [], marker="x", ls="", color=RED, ms=4.5, mew=0.9),
                        Line2D([], [], marker="+", ls="", color="0.3", ms=5, mew=0.7), Line2D([], [], color="0.5", lw=0.7, ls=":")],
               labels=["a recorded frame separates the events", "no separating frame, order shown correctly", "no separating frame, order reversed",
                       "reading failed the tracking check", "shown gap = true gap"],
               loc="lower center", bbox_to_anchor=(0.53, -0.012), ncol=3, fontsize=7.3, frameon=False, columnspacing=1.3, handletextpad=0.4,
               labelspacing=0.3)
    return save(fig, TS / "fig_recordings_paper.png")


# ---------------------------------------------------------------- 4. re-timing results

def retiming() -> Path:
    import run_order_aware as oa
    fig = plt.figure(figsize=(WIDTH, 2.7))
    ax = fig.add_axes([0.075, 0.30, 0.50, 0.615])
    notes = []
    summary = json.loads((oa.OUT / "summary.json").read_text(encoding="utf-8"))
    for name, label, colour in (("carom", "carom match", "k"), ("external", "overhead replay", BLUE)):
        truth = np.load(oa.SOURCES[name][0] / "truth_positions.npy")
        recs = {(r["segment_start"], r["stride"], r["phase"]): r for r in oa.rows_of(oa.OUT / name / "recordings.jsonl")}
        plain, mine = [], []
        for key, rec in recs.items():
            with np.load(oa.OUT / name / "positions" / f"{key[0]}_s{key[1]}_p{key[2]}.npz") as z:
                acted, valid, eb, eo = oa.position_errors(rec, z["base"], z["output"], truth)
            plain.append(eb[acted & valid])
            mine.append(eo[acted & valid])
        plain, mine = np.concatenate(plain), np.concatenate(mine)
        both = ~np.isnan(plain) & ~np.isnan(mine)
        y = 100 * np.arange(1, both.sum() + 1) / both.sum()
        ax.plot(np.sort(plain[both]), y, "--", color=colour, lw=1.0)
        ax.plot(np.sort(mine[both]), y, "-", color=colour, lw=1.3)
        for values, marker in ((plain[both], "x"), (mine[both], "o")):
            ax.plot(np.median(values), 50, marker, color=colour, ms=4.2, mew=1.0, zorder=5)
        e = summary[name]["position_error_new_frames"]["acted"]            # the report's numbers, as rounded there
        assert (e["both_tracked"], e["ball_frames"]) == (int(both.sum()), len(plain))
        notes.append(f"{label}: n = {e['both_tracked']:,}, median {e['median_px_plain']:.2f} → {e['median_px_order_aware']:.2f} px; "
                     f"ball not found in {e['lost_plain']} → {e['lost_order_aware']} of {e['ball_frames']:,} re-drawn frames")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 150)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(PLAIN)
    ax.set_xlabel("distance from the ball's true position (px)", labelpad=1.5)
    ax.set_ylabel("re-drawn ball frames (cumulative %)", labelpad=1)
    ax.legend(handles=[Line2D([], [], color="0.4", lw=1.0, ls="--"), Line2D([], [], color="0.4", lw=1.3),
                       Line2D([], [], color="k", lw=1.3), Line2D([], [], color=BLUE, lw=1.3)],
              labels=["RIFE", "RIFE + re-timing", "carom match", "overhead replay"], loc="lower right", fontsize=7.3, frameon=False,
              handlelength=2.2, borderaxespad=0.3, labelspacing=0.25)
    panel_title(ax, "(a) where the tracker finds a re-drawn ball (frames found in both outputs)")
    tidy(ax)
    for i, note in enumerate(notes):
        fig.text(0.075, 0.105 - i * 0.055, note, fontsize=7.0, color="0.2")

    g = summary["carom"]["groups"]["all"]
    both_right = g["paired_both_measured"] - g["fixed"] - g["broken"] - g["both_wrong"]
    cells = [[both_right, g["broken"]], [g["fixed"], g["both_wrong"]]]
    shade = [["0.94", "#fddbc7"], ["#d9f0d3", "0.86"]]
    ax = fig.add_axes([0.725, 0.30, 0.255, 0.42])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((j - 0.48, i - 0.47), 0.96, 0.94, color=shade[i][j], lw=0))
            ax.text(j, i, f"{cells[i][j]:,}", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_xticks([0, 1], ["right", "wrong"])
    ax.set_yticks([0, 1], ["right", "wrong"])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("order shown by RIFE + re-timing", labelpad=3)
    ax.set_ylabel("order shown by RIFE", labelpad=3)
    ax.tick_params(length=0, pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.655, 0.955, f"(b) the same {g['paired_both_measured']:,} carom cases\n      without a separating frame", fontsize=8,
             va="top", linespacing=1.2)
    return save(fig, oa.OUT / "fig_retiming_results_paper.png")


# ---------------------------------------------------------------- 5. safeguards

def safeguards() -> Path:
    fig = plt.figure(figsize=(WIDTH, 2.4))
    ext = json.loads((TS / "external" / "summary.json").read_text(encoding="utf-8"))
    ax = fig.add_axes([0.075, 0.2, 0.42, 0.68])
    steps = ("frozen", "verifier", "combo")
    wrong = 0
    for name, s in ext["quality"].items():
        y = [100 * s[k][0] / s["cases"] for k in steps]
        wrong += sum(s[k][1] for k in steps)
        colour, lw, z = ("k", 1.5, 5) if name == "original frames" else ((BLUE, 0.7, 3) if name.endswith("short") else (ORANGE, 0.7, 2))
        ax.plot(range(3), y, "-o", color=colour, lw=lw, ms=2.6, alpha=1 if name == "original frames" else 0.75, zorder=z)
    totals = ext["quality_totals"]
    ax.set_xticks(range(3), [f"frozen tracker\n{totals['frozen'][0]:,} certified", f"+ learned verifier\n{totals['verifier'][0]:,}",
                             f"+ no-gap rule\n{totals['combo'][0]:,}"])
    ax.set_xlim(-0.2, 3.05)
    ax.set_ylim(0, 70)
    ax.set_ylabel("share of 1,260 cases certified (%)", labelpad=1)
    for y, text, colour in ((61.5, "original frames", "k"), (41, "12 poorer copies,\nshort exposure", BLUE),
                            (5, "12 poorer copies,\nlong exposure", ORANGE)):
        ax.text(2.1, y, text, color=colour, fontsize=7.3, va="center", linespacing=1.15)
    ax.text(-0.15, 67, f"wrong-order certifications: {wrong} at every step", fontsize=7.3)
    panel_title(ax, "(a) overhead replay, 25 source conditions")
    tidy(ax)

    ev = json.loads((TS / "evidence-review" / "summary.json").read_text(encoding="utf-8"))["all"]
    ax = fig.add_axes([0.685, 0.33, 0.30, 0.42])
    bars = (("wrong\ncertifications", [("rejected", ev["wrong_caught"], "#d9f0d3"), ("unsure", ev["wrong_unsure"], "0.86"),
                                         ("kept", ev["wrong_kept"], "#fddbc7")]),
            ("correct\ncertifications", [("kept", ev["right_kept"], "#d9f0d3"), ("unsure", ev["right_unsure"], "0.86"),
                                          ("rejected", ev["right_rejected"], "#fddbc7")]))
    for i, (_, parts) in enumerate(bars):
        left = 0
        for label, n, colour in parts:
            if not n:
                continue
            ax.barh(i, n, left=left, height=0.62, color=colour, edgecolor="k", lw=0.5)
            if n >= 3:
                ax.text(left + n / 2, i, f"{label} {n}", ha="center", va="center", fontsize=7.5)
            else:
                x, ha = (20.0, "right") if label == "kept" else (left + n / 2 - 3.4, "center")
                ax.annotate(f"{label} {n}", xy=(left + n / 2, i - 0.31), xytext=(x, i - 0.74), fontsize=7.3, ha=ha,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkA=1, shrinkB=0))
            left += n
    ax.set_yticks([0, 1], [name for name, _ in bars])
    ax.set_ylim(1.55, -1.0)
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("evidence frames reviewed", labelpad=1.5)
    tidy(ax)
    fig.text(0.575, 0.955, "(b) one reviewer, answers hidden,\n      40 evidence frames", fontsize=8, va="top", linespacing=1.2)
    fig.text(0.685, 0.085, f"median {ev['time_all']['median_s']} s per frame", fontsize=7.3, color="0.25")
    return save(fig, TS / "fig_safeguards_paper.png")


FIGURES = {"concept": concept, "holdout": holdout, "recordings": recordings, "retiming": retiming, "safeguards": safeguards}


def main() -> None:
    pp.style()
    for name in (sys.argv[1:] or FIGURES):
        print(FIGURES[name]())


if __name__ == "__main__":
    main()
