"""Build the evidence-frame review: can a person catch the checker's tracking errors by looking
at the one real frame that a tier-1 certification rests on?

From the source-quality study (trust-study/quality) this picks
  20 wrong certifications  (tier 1 certified the reverse order; cause = tracking error,
                            one per recording so no two are near copies)
  20 right certifications  (tier 1 certified the true order and the tracked positions sit on
                            the true balls), one from the same quality condition as each wrong one
rebuilds each recording exactly as the study did, and draws the evidence frame (the kept frame
in which one event has happened and the other has not) with the two tracked positions marked.
The reviewer answers, per image, whether both marks sit on the named balls.

Writes into trust-study/evidence-review/:
  review.html          self-contained review page (images embedded; records answers and time)
  key.txt              answer key, base64-encoded so it is not read by accident before the review
  items.json           what each item is, without the answer (condition, pair, frame)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_carom_quality as cq  # noqa: E402
import run_real_carom as rc  # noqa: E402

SEED = 20261110
N_WRONG_SHORT, N_WRONG_LONG = 8, 12
WRONG_MIN_ERROR_PX = 10.0          # a wrong item's mark is at least this far from its ball
RIGHT_MAX_ERROR_PX = 5.0           # a right item's marks are both within this of their balls
LETTER = {"white": "W", "yellow": "Y", "red": "R"}
MARK = (255, 0, 255)


def expected_position(pos_truth, j, t, stride, exposure, seg_end, lo):
    if exposure == "short":
        return pos_truth[int(round(t)), j]
    before = (stride - 1) // 2
    for k in range(int(np.floor(t)) - stride, int(np.ceil(t)) + stride + 1):
        span = np.arange(k - before, min(k - before + stride, seg_end))
        span = span[span >= lo]
        if len(span) and abs(span.mean() - t) < 1e-6:
            return np.nanmean(pos_truth[span, j], axis=0)
    return np.array([np.nan, np.nan])


class Rebuilder:
    """Rebuilds one recording of the quality study (same frames, exposure, encoding and tracker)."""

    def __init__(self, video: Path, truth: dict, work: Path):
        self.video, self.truth, self.work = video, truth, work
        self.cuts = truth["cuts"]
        self.stretch = {s0: (lo, hi) for s0, lo, hi in rc.stretches([p for p in truth["pairs"] if p["usable"]])}
        self.cache = {}

    def frames(self, s0):
        if s0 not in self.cache:
            self.cache.clear()
            lo, hi = self.stretch[s0]
            s1 = self.cuts[self.cuts.index(s0) + 1]
            self.cache[s0] = rc.read_frames(self.video, lo, min(hi + max(rc.STRIDES), s1 - 1))
        return self.cache[s0]

    def recording(self, cond: dict, s0: int, stride: int, phase: int):
        lo, hi = self.stretch[s0]
        s1 = self.cuts[self.cuts.index(s0) + 1]
        size = cq.scaled_size(cond["scale"])
        sx, sy = size[0] / cq.CROP_W, size[1] / cq.CROP_H
        polygon = np.asarray(self.truth["table_polygons"][self.cuts.index(s0)])
        area = rc.polygon_mask(cq.to_working(polygon, sx, sy).tolist(), *size, grow=max(2, int(round(6 * (sx + sy) / 2))))
        idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
        kept, times = cq.exposed(self.frames(s0), lo, idx, stride, cond["exposure"], s1)
        small = cq.degrade(kept, size, cond["crf"], rc.FPS / stride, self.work)
        with cq.tracker_scale(sx, sy):
            pos = cq.to_original(rc.track(small, area, step=stride), sx, sy)
            margin = rc.MARGIN
        return {"small": small, "times": times, "pos": pos, "margin": margin, "lo": lo, "seg_end": s1, "size": size}


def evidence(rec: dict, pair: dict, reverse: bool):
    """Index of the first kept frame in the window that carries the certification."""
    w0, w1 = pair["window"]
    f = rc.progress(rec["pos"], pair["first"])
    s = rc.progress(rec["pos"], pair["second"])
    m = rec["margin"]
    for i, t in enumerate(rec["times"]):
        if not (w0 <= t <= w1) or np.isnan(f[i]) or np.isnan(s[i]):
            continue
        if (reverse and s[i] > m and f[i] < -m) or (not reverse and f[i] > m and s[i] < -m):
            return i
    return None


def render(rec: dict, i: int, pair: dict, font) -> Image.Image:
    img = Image.fromarray(rec["small"][i]).resize((cq.CROP_W, cq.CROP_H), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    for spec in (pair["first"], pair["second"]):
        j = rc.BALLS.index(spec["ball"])
        x, y = rec["pos"][i, j]
        d.ellipse((x - 22, y - 22, x + 22, y + 22), outline=MARK, width=3)
        d.text((x + 24, y - 34), LETTER[spec["ball"]], fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    return img


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, default=ROOT / "trust-study" / "carom" / "source" / "carom_billiards.webm")
    ap.add_argument("--output", type=Path, default=ROOT / "trust-study" / "evidence-review")
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    truth = json.loads((ROOT / "trust-study/carom/truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(ROOT / "trust-study/carom/truth_positions.npy")
    pairs = {p["pair_id"]: p for p in truth["pairs"]}
    records = [json.loads(l) for l in (ROOT / "trust-study/quality/records.jsonl").read_text(encoding="utf-8").splitlines()]
    post = json.loads((ROOT / "trust-study/quality/post_hoc.json").read_text(encoding="utf-8"))["cases"]
    conds = {cq.condition_key(c): c for c in cq.conditions()}
    rng = random.Random(SEED)
    rb = Rebuilder(args.video, truth, args.work)
    font = ImageFont.truetype("arial.ttf", 26)

    # wrong pool: one tracking-error case per recording
    episodes = {}
    for c in post:
        if c["cause"] == "tracking error":
            episodes.setdefault((c["condition"], c["segment_start"], c["stride"], c["phase"]), c)
    short = sorted(k for k in episodes if k[0].endswith("short"))
    long_ = sorted(k for k in episodes if k[0].endswith("long"))
    rng.shuffle(short), rng.shuffle(long_)
    items = []

    def add_wrong(keys, n):
        got = 0
        for key in keys:
            if got == n:
                break
            cond, s0, stride, phase = key
            c = episodes[key]
            pair = pairs[c["pair_id"]]
            rec = rb.recording(conds[cond], s0, stride, phase)
            i = evidence(rec, pair, reverse=True)
            if i is None:
                continue
            errs = [float(np.hypot(*(rec["pos"][i, rc.BALLS.index(sp["ball"])] - expected_position(
                pos_truth, rc.BALLS.index(sp["ball"]), rec["times"][i], stride, conds[cond]["exposure"], rec["seg_end"], rec["lo"]))))
                    for sp in (pair["first"], pair["second"])]
            if not max(errs) > WRONG_MIN_ERROR_PX:
                continue
            items.append({"kind": "wrong", "condition": cond, "segment_start": s0, "stride": stride, "phase": phase,
                          "pair_id": pair["pair_id"], "label": pair["label"], "frame_time": float(rec["times"][i]),
                          "errors_px": [round(e, 1) for e in errs], "image": render(rec, i, pair, font)})
            got += 1
        return got

    def add_right(cond):
        cands = [(r, c) for r in records if r["condition"] == cond for c in r["cases"] if c["tier1"] == "cause_first"]
        rng.shuffle(cands)
        used = {(it["segment_start"], it["stride"], it["phase"]) for it in items if it["condition"] == cond}
        for r, c in cands[:200]:
            if (r["segment_start"], r["stride"], r["phase"]) in used:
                continue
            pair = pairs[c["pair_id"]]
            rec = rb.recording(conds[cond], r["segment_start"], r["stride"], r["phase"])
            i = evidence(rec, pair, reverse=False)
            if i is None:
                continue
            errs = [float(np.hypot(*(rec["pos"][i, rc.BALLS.index(sp["ball"])] - expected_position(
                pos_truth, rc.BALLS.index(sp["ball"]), rec["times"][i], r["stride"], conds[cond]["exposure"], rec["seg_end"], rec["lo"]))))
                    for sp in (pair["first"], pair["second"])]
            if not max(errs) <= RIGHT_MAX_ERROR_PX:
                continue
            items.append({"kind": "right", "condition": cond, "segment_start": r["segment_start"], "stride": r["stride"],
                          "phase": r["phase"], "pair_id": pair["pair_id"], "label": pair["label"],
                          "frame_time": float(rec["times"][i]), "errors_px": [round(e, 1) for e in errs],
                          "image": render(rec, i, pair, font)})
            return True
        return False

    n_short = add_wrong(short, N_WRONG_SHORT)
    n_long = add_wrong(long_, N_WRONG_SHORT + N_WRONG_LONG - n_short)
    for it in [x for x in items if x["kind"] == "wrong"]:
        if not add_right(it["condition"]):
            raise RuntimeError(f"no right item for {it['condition']}")
        print(it["condition"], "wrong + right ready", flush=True)

    # two worked examples for the instructions, not scored: from recordings not used above
    used = {(it["condition"], it["segment_start"], it["stride"], it["phase"]) for it in items}
    examples = []
    for kind, keys in (("wrong", long_[::-1]), ("right", None)):
        if kind == "wrong":
            for key in keys:
                if key in used:
                    continue
                cond, s0, stride, phase = key
                pair = pairs[episodes[key]["pair_id"]]
                rec = rb.recording(conds[cond], s0, stride, phase)
                i = evidence(rec, pair, reverse=True)
                if i is not None:
                    examples.append({"kind": "wrong", "image": render(rec, i, pair, font)})
                    break
        else:
            cond = "1080p crf18 short"
            for r in records:
                if r["condition"] != cond or (cond, r["segment_start"], r["stride"], r["phase"]) in used:
                    continue
                c = next((c for c in r["cases"] if c["tier1"] == "cause_first"), None)
                if c is None:
                    continue
                pair = pairs[c["pair_id"]]
                rec = rb.recording(conds[cond], r["segment_start"], r["stride"], r["phase"])
                i = evidence(rec, pair, reverse=False)
                if i is not None:
                    examples.append({"kind": "right", "image": render(rec, i, pair, font)})
                    break

    rng.shuffle(items)
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    ids = set()
    while len(ids) < len(items):
        ids.add("".join(rng.choice(letters) for _ in range(4)))
    for it, code in zip(items, sorted(ids, key=lambda _: rng.random())):
        it["id"] = code
    args.output.mkdir(parents=True, exist_ok=True)
    key = {it["id"]: {k: v for k, v in it.items() if k not in ("image",)} for it in items}
    (args.output / "key.txt").write_text(
        "# answer key, base64 JSON. Do not decode before the review is finished.\n"
        + base64.b64encode(json.dumps(key, ensure_ascii=False).encode()).decode() + "\n", encoding="utf-8")
    (args.output / "items.json").write_text(json.dumps(
        [{"id": it["id"], "condition_hidden_until_scored": True} for it in items], indent=1), encoding="utf-8")
    page = (ROOT / "tools" / "evidence_review_template.html").read_text(encoding="utf-8")
    payload = {"items": [{"id": it["id"], "src": to_data_uri(it["image"])} for it in items],
               "examples": [{"kind": e["kind"], "src": to_data_uri(e["image"])} for e in examples]}
    (args.output / "review.html").write_text(page.replace("/*DATA*/null", json.dumps(payload)), encoding="utf-8")
    print(f"items {len(items)} (wrong {sum(i['kind'] == 'wrong' for i in items)}: short {n_short}, long {n_long}), "
          f"examples {len(examples)} -> {args.output / 'review.html'}")


if __name__ == "__main__":
    main()
