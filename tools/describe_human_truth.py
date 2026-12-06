"""Post hoc look at the blind human reading (written after its result was seen; changes no verdict).

The pre-set criterion failed for the first reader: in 3 of 45 items the tool's stated order was the
opposite of the reader's. This tool describes how the reader's frames relate to the tracker's:

  offsets      reader's frame minus the first frame in which the tracker's track is past the line
  leading edge does the offset look like 'the ball's edge reaches the line' (radius / speed frames early)?
  swaps        items where the reader's two frames match the tracker's two crossings the other way round
  close-ups    for every item where the reader and the tool, or the reader and the tracker, disagree:
               the original frames at the reader's frame and at the tracker's crossing, magnified,
               with the tracker's centre marked, for a person to look at

Reads trust-study/human-truth/ (key, one reader's results). Writes post_hoc.json and post_hoc/item_NN.png there.
Usage: python tools/describe_human_truth.py [reviewer name]
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_real_carom as rc  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402
import score_human_truth as sc  # noqa: E402

OUT = ROOT / "trust-study" / "human-truth"
RADIUS = {"carom": 13.0, "external": 18.0}     # rough ball radius in the picture, px (for the leading-edge comparison only)


def closeup(item: dict, answer: dict, pos: np.ndarray) -> Image.Image:
    """Rows = the two events; columns = the reader's frame, the frame before the tracker's crossing, the frame after it."""
    scale = 1.0 if item["dataset"] == "carom" else 980 / 1530
    tiles = []
    for n, (e, t, ev) in enumerate(zip(item["events"], item["tracker_times"], answer["events"])):
        j = rc.BALLS.index(e["ball"])
        for label, f in (("reader", item["window"][0] + ev["frame"]), ("tracker: before", math.floor(t)), ("tracker: after", math.floor(t) + 1)):
            img = Image.open(OUT / "review" / "frames" / f"{item['id']:02d}" / f"{f - item['window'][0]:02d}.jpg").convert("RGB")
            cx, cy = pos[f, j] * scale
            crop = img.crop((int(cx - 70), int(cy - 70), int(cx + 70), int(cy + 70))).resize((280, 280), Image.LANCZOS)
            d = ImageDraw.Draw(crop)
            d.text((4, 4), f"event {n + 1}: {e['ball']} {e['axis']}={e['line']} dir {e['direction']:+d}", fill=(255, 255, 255))
            d.text((4, 18), f"{label}, frame {f}", fill=(255, 255, 0))
            d.line([(140, 132), (140, 148)], fill=(0, 255, 0))
            d.line([(132, 140), (148, 140)], fill=(0, 255, 0))
            tiles.append(np.array(crop))
    return Image.fromarray(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "reviewer1"
    key = json.loads(base64.b64decode((OUT / "key.txt").read_text(encoding="utf-8")).decode("utf-8"))
    answers = {a["id"]: a for a in json.loads((OUT / f"human_truth_results_{name}.json").read_text(encoding="utf-8"))["answers"]}
    truth = {d: e2e.truth_of(d)[0] for d in ("carom", "external")}
    rows = {r["id"]: r for r in sc.rows_for(key["items"], list(answers.values()))}
    (OUT / "post_hoc").mkdir(exist_ok=True)
    offsets, edge, items = [], [], []
    for item in key["items"]:
        pos, a, row = truth[item["dataset"]], answers[item["id"]], rows[item["id"]]
        mine, theirs = [], []
        for e, t, ev in zip(item["events"], item["tracker_times"], a["events"]):
            if ev["answer"] != "frame":
                continue
            j, ax = rc.BALLS.index(e["ball"]), "xy".index(e["axis"])
            q = math.floor(t)
            speed = max(abs(float(pos[q + 1, j, ax] - pos[q, j, ax])), 0.5)
            off = item["window"][0] + ev["frame"] - (q + 1)
            offsets.append(off)
            edge.append(off + round(RADIUS[item["dataset"]] / speed))      # 0 = exactly 'the edge reaches the line'
            mine.append(item["window"][0] + ev["frame"])
            theirs.append(t)
        tool_differs = row["tool"] == "stated" and row["human"] == "decided" and row["tool_first"] != row["human_first"]
        tracker_differs = row["human"] == "decided" and row["tracker_first"] is not None and row["tracker_first"] != row["human_first"]
        if tool_differs or tracker_differs:
            # distance in frames from each of the reader's frames to the tracker's crossing of the same event, and of the other event
            own = [abs(mine[0] - theirs[0]), abs(mine[1] - theirs[1])]
            other = [abs(mine[0] - theirs[1]), abs(mine[1] - theirs[0])]
            swapped = max(other) < min(own)        # both of the reader's frames sit closer to the other event's crossing than either sits to its own
            closeup(item, a, pos).save(OUT / "post_hoc" / f"item_{item['id']:02d}.png")
            items.append({"id": item["id"], "dataset": item["dataset"], "shot": item["shot"], "set": item["set"],
                          "tool": row["tool"], "tool_differs_from_reader": bool(tool_differs), "tracker_differs_from_reader": bool(tracker_differs),
                          "reader_frames": mine, "tracker_times": [round(t, 2) for t in theirs],
                          "frames_from_own_crossing": [round(v, 2) for v in own], "frames_from_other_crossing": [round(v, 2) for v in other],
                          "reader_frames_match_the_tracker_crossings_swapped": bool(swapped)})
    off, edge = np.array(offsets), np.array(edge)
    out = {"reader": name,
           "frame_offset": {"n": int(len(off)), "earlier_than_tracker": int((off < 0).sum()), "same": int((off == 0).sum()), "later": int((off > 0).sum()),
                            "median": float(np.median(off)), "within_1_frame_of_centre_crossing": int((np.abs(off) <= 1).sum()),
                            "within_1_frame_of_leading_edge": int((np.abs(edge) <= 1).sum()),
                            "histogram": {str(int(v)): int((off == v).sum()) for v in sorted(set(off.tolist()))}},
           "disagreements": items,
           "tool_differs_items": sum(i["tool_differs_from_reader"] for i in items),
           "of_those_reader_frames_swapped": sum(i["tool_differs_from_reader"] and i["reader_frames_match_the_tracker_crossings_swapped"] for i in items)}
    (OUT / "post_hoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=1))
    for i in items:
        print(i)


if __name__ == "__main__":
    main()
