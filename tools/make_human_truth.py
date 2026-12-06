"""Builds the page for a blind human reading of event order from the original 30 fps frames.

Why: the end-to-end test judged the tool against ball tracks made by the same colour tracker the
tool uses. If both follow the wrong object, the error stays hidden. Here a person reads the order
of two line crossings directly from the original frames, without tracker marks and without seeing
what the tool said.

Items = distinct event pairs, sampled per camera shot with a fixed seed:
  set R  pairs from the dense-video pair list of the earlier studies (did the tool find and judge them?)
  set P  pairs for which the tool stated an order on the PRIMARY recording (was it right? do the events exist?)
Pairs shown in sample_report.html are left out. The two events of an item are shown in random order.

Output (trust-study/human-truth/):
  review/index.html + review/frames/NN/KK.jpg   the page: whole table, the two lines drawn in, nothing else
  key.txt                                        base64 JSON: what each item is, the tool's outcome, the tracker's times
Usage: python tools/make_human_truth.py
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
import orderguard_check as og  # noqa: E402
import run_external_check as external  # noqa: E402
import run_order_aware as oa  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402

OUT = ROOT / "trust-study" / "human-truth"
PRIMARY = (4, 2)             # spacing and starting offset of the recording the tool is run on
PER_SHOT = {"R": 6, "P": 6}  # items per camera shot and set
SEED = 20261122
PAD, MAX_FRAMES = 5, 40      # original frames shown before the first and after the last event; cap per item
WIDTH = 980                  # frames are shown at this width
COLOURS = ((255, 140, 0), (190, 110, 255))      # event 1 (orange), event 2 (purple)
NAMES = {"white": "흰 공", "yellow": "노란 공", "red": "빨간 공"}


def pair_key(a: tuple, b: tuple) -> frozenset:
    return frozenset((a, b))


def recording(dataset: str, shot: int | None = None, primary: tuple = PRIMARY):
    for rec in e2e.recordings(dataset):
        if (rec["stride"], rec["phase"]) == primary and (shot is None or rec["segment_start"] == shot):
            yield rec


def shown_in_sample() -> set:
    """Pairs whose order is displayed on the sample report page (the first 40 stated orders of that recording)."""
    dataset, shot, stride, phase = e2e.SAMPLE
    rec = next(recording(dataset, shot, (stride, phase)))
    t = og.check(rec["inputs"], float(stride), e2e.model_for(dataset, shot))["trackers"]["verified"]
    stated = [d for d in t["decisions"] if d["decision"] == "order_established"][:40]
    return {(shot, pair_key(e2e.identity(d["a"]), e2e.identity(d["b"]))) for d in stated}


def event_of(identity: tuple) -> dict:
    return dict(zip(("ball", "axis", "line", "direction"), identity))


def sample_items(rng: np.random.Generator) -> list[dict]:
    excluded = shown_in_sample()
    items = []
    for dataset in ("carom", "external"):
        pos_truth, frozen_pairs = e2e.truth_of(dataset)
        for rec in recording(dataset):
            shot, idx = int(rec["segment_start"]), rec["idx"]
            decisions = og.check(rec["inputs"], float(rec["stride"]), e2e.model_for(dataset, shot))["trackers"]["verified"]["decisions"]
            by_key = {pair_key(e2e.identity(d["a"]), e2e.identity(d["b"])): d for d in decisions}
            frozen = {}
            for p in frozen_pairs:
                if p["family"] == "crossing" and (dataset != "carom" or p["segment"][0] == shot) and idx[0] <= p["window"][0] and idx[-1] >= p["window"][1]:
                    frozen.setdefault(pair_key(e2e.frozen_identity(p["first"]), e2e.frozen_identity(p["second"])), p)
            pools = {"R": sorted((k for k in frozen if (shot, k) not in excluded), key=lambda k: sorted(k)),
                     "P": sorted((k for k, d in by_key.items() if d["decision"] == "order_established" and (shot, k) not in excluded), key=lambda k: sorted(k))}
            chosen = set()
            for group in ("R", "P"):
                pool = [k for k in pools[group] if k not in chosen]
                for i in rng.permutation(len(pool))[:PER_SHOT[group]]:
                    key = pool[int(i)]
                    chosen.add(key)
                    events = [event_of(e) for e in sorted(key)]
                    if rng.random() < 0.5:
                        events.reverse()
                    d, p = by_key.get(key), frozen.get(key)
                    reference = []
                    for e in events:                           # the tracker's own crossing time, where it has one
                        if p is not None:
                            which = "first" if e2e.frozen_identity(p["first"]) == e2e.identity(e) else "second"
                            reference.append(p[f"{which}_time"])
                        else:
                            mine = d["a"] if e2e.identity(d["a"]) == e2e.identity(e) else d["b"]
                            reference.append(e2e.true_crossing(pos_truth, mine, int(idx[mine["i"]]), int(idx[mine["k"]]))[0])
                    if p is not None:
                        earliest, latest = math.floor(min(p["first_time"], p["second_time"])), math.ceil(max(p["first_time"], p["second_time"]))
                    else:
                        earliest, latest = int(idx[min(d["a"]["i"], d["b"]["i"])]), int(idx[max(d["a"]["k"], d["b"]["k"])])
                    t0, t1 = max(int(idx[0]), earliest - PAD), min(int(idx[-1]), latest + PAD)
                    if t1 - t0 + 1 > MAX_FRAMES:
                        raise RuntimeError(f"item window of {t1 - t0 + 1} frames")
                    tool = {"found": d is not None, "decision": None if d is None else d["decision"], "first": None}
                    if d is not None and d["first"] is not None:
                        tool["first"] = 1 + [e2e.identity(e) for e in events].index(e2e.identity(d[d["first"]]))
                    items.append({"dataset": dataset, "shot": shot, "set": group, "events": events, "window": [t0, t1],
                                  "tool": tool, "tracker_times": reference})
    order = rng.permutation(len(items))
    return [{"id": n + 1, **items[int(i)]} for n, i in enumerate(order)]


def draw(frame: np.ndarray, events: list[dict]) -> Image.Image:
    """The whole table with the two lines (and an arrow for the crossing direction) drawn in."""
    scale = min(1.0, WIDTH / frame.shape[1])
    img = Image.fromarray(frame).convert("RGB")
    if scale < 1:
        img = img.resize((WIDTH, round(frame.shape[0] * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    for n, (e, colour) in enumerate(zip(events, COLOURS)):
        c = e["line"] * scale
        slot = 26 + 44 * n                                 # the two arrows sit at different places along their lines
        if e["axis"] == "x":
            d.line([(c, 0), (c, img.height)], fill=colour, width=2)
            tip = c + 16 * e["direction"]
            d.polygon([(tip, slot), (c + 3 * e["direction"], slot - 8), (c + 3 * e["direction"], slot + 8)], fill=colour)
        else:
            d.line([(0, c), (img.width, c)], fill=colour, width=2)
            tip = c + 16 * e["direction"]
            d.polygon([(slot, tip), (slot - 8, c + 3 * e["direction"]), (slot + 8, c + 3 * e["direction"])], fill=colour)
    return img


def describe(e: dict, n: int) -> str:
    line = ("주황", "보라")[n] + (" 세로선" if e["axis"] == "x" else " 가로선")
    way = {("x", 1): "왼쪽에서 오른쪽으로", ("x", -1): "오른쪽에서 왼쪽으로", ("y", 1): "위에서 아래로", ("y", -1): "아래에서 위로"}[(e["axis"], e["direction"])]
    return f"{NAMES[e['ball']]}이 {line}을 {way} 넘음"


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>원본 프레임 순서 판독</title>
<style>
body{font-family:sans-serif;margin:16px auto;max-width:1010px;padding:0 10px;color:#111}
img{width:980px;max-width:100%;border:1px solid #888;display:block}
button{font-size:15px;padding:7px 12px;margin:3px}
.ev{padding:6px 8px;margin:6px 0;border-left:8px solid}
.e1{border-color:rgb(255,140,0)} .e2{border-color:rgb(190,110,255)}
.ans{font-weight:bold;margin-left:8px}
#bar{display:flex;align-items:center;gap:10px;margin:8px 0}
input[type=range]{flex:1}
.hide{display:none}
</style>
<div id="intro">
<h2>원본 프레임에서 사건 순서 읽기</h2>
<p>문항마다 당구대 전체가 보이는 원본 프레임 여러 장이 있습니다. 선 두 개가 그려져 있고, 사건은 "어떤 공이 어떤 선을 넘는 것"입니다.</p>
<ul>
<li>프레임을 앞뒤로 넘기면서(키보드 ← →), <b>공의 중심이 선을 넘어선 첫 프레임</b>을 찾으세요. 화살표는 넘는 방향입니다.</li>
<li>그 프레임에서 사건 1이면 키 <b>1</b>, 사건 2이면 키 <b>2</b>를 누릅니다(또는 버튼).</li>
<li>보이는 구간 안에서 공이 그 선을 넘지 않으면 "넘지 않음", 가려지거나 흐려서 모르겠으면 "판단 불가"를 고르세요.</li>
<li>두 사건에 모두 답하면 Enter로 다음 문항으로 갑니다. 고친 뒤 넘어가도 됩니다.</li>
<li>도중에 창을 새로 고치면 처음부터 다시 해야 합니다. 끝나면 결과 파일이 내려받아집니다.</li>
</ul>
<p>판독자 이름(파일 이름에 들어갑니다): <input id="who" value="reviewer1"></p>
<button id="start">판독 시작</button>
</div>
<div id="work" class="hide">
<h3 id="head"></h3>
<div class="ev e1"><span id="d1"></span><span class="ans" id="a1"></span><br>
<button onclick="mark(0,'frame')">지금 프레임에서 처음 넘음 (1)</button><button onclick="mark(0,'none')">넘지 않음</button><button onclick="mark(0,'unsure')">판단 불가</button></div>
<div class="ev e2"><span id="d2"></span><span class="ans" id="a2"></span><br>
<button onclick="mark(1,'frame')">지금 프레임에서 처음 넘음 (2)</button><button onclick="mark(1,'none')">넘지 않음</button><button onclick="mark(1,'unsure')">판단 불가</button></div>
<div id="bar"><button onclick="step(-1)">◀</button><input type="range" id="slider" min="0" value="0"><button onclick="step(1)">▶</button><span id="count"></span></div>
<img id="frame">
<p><button id="next" onclick="next()" disabled>다음 문항 (Enter)</button></p>
</div>
<div id="done" class="hide"><h2>끝났습니다</h2><p>결과 파일이 내려받아졌습니다. <code>trust-study/human-truth/</code> 폴더에 넣어 주세요.</p></div>
<script>
const ITEMS = __ITEMS__;
let i = -1, k = 0, answers = [], current = null, began = 0, started = null, cache = [];
const $ = id => document.getElementById(id);
function path(item, f){ return 'frames/' + String(item.id).padStart(2,'0') + '/' + String(f).padStart(2,'0') + '.jpg'; }
function show(){ $('frame').src = cache[k].src; $('slider').value = k; $('count').textContent = '프레임 ' + (k+1) + ' / ' + ITEMS[i].frames; }
function step(d){ k = Math.max(0, Math.min(ITEMS[i].frames - 1, k + d)); show(); }
function text(a){ return a === null ? '' : a.answer === 'frame' ? '프레임 ' + (a.frame + 1) : a.answer === 'none' ? '넘지 않음' : '판단 불가'; }
function mark(e, answer){ current[e] = {answer: answer, frame: answer === 'frame' ? k : null}; $('a1').textContent = text(current[0]); $('a2').textContent = text(current[1]);
  $('next').disabled = !(current[0] && current[1]); }
function load(){ const item = ITEMS[i]; k = 0; current = [null, null]; began = Date.now();
  cache = []; for (let f = 0; f < item.frames; f++){ const im = new Image(); im.src = path(item, f); cache.push(im); }
  $('head').textContent = '문항 ' + (i+1) + ' / ' + ITEMS.length; $('d1').textContent = '사건 1: ' + item.events[0]; $('d2').textContent = '사건 2: ' + item.events[1];
  $('a1').textContent = ''; $('a2').textContent = ''; $('next').disabled = true; $('slider').max = item.frames - 1; show(); }
function next(){ if (!(current[0] && current[1])) return;
  answers.push({id: ITEMS[i].id, events: current, seconds: (Date.now() - began) / 1000});
  i++; if (i < ITEMS.length) { load(); return; }
  const who = $('who').value.replace(/[^A-Za-z0-9_-]/g, '') || 'reviewer';
  const blob = new Blob([JSON.stringify({reviewer: who, started: started, finished: new Date().toISOString(), answers: answers}, null, 1)], {type: 'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'human_truth_results_' + who + '.json'; a.click();
  $('work').classList.add('hide'); $('done').classList.remove('hide'); }
$('start').onclick = () => { started = new Date().toISOString(); $('intro').classList.add('hide'); $('work').classList.remove('hide'); i = 0; load(); };
$('slider').oninput = e => { k = +e.target.value; show(); };
document.addEventListener('keydown', e => { if (i < 0 || i >= ITEMS.length) return;
  if (e.key === 'ArrowLeft') step(-1); else if (e.key === 'ArrowRight') step(1); else if (e.key === '1') mark(0, 'frame'); else if (e.key === '2') mark(1, 'frame');
  else if (e.key === 'Enter') next(); });
</script></html>
"""


def main() -> None:
    rng = np.random.default_rng(SEED)
    items = sample_items(rng)
    frames_dir = OUT / "review" / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    overhead = None
    for item in items:
        t0, t1 = item["window"]
        if item["dataset"] == "carom":
            frames = rc.read_frames(oa.SOURCES["carom"][2], t0, t1)
        else:
            overhead = external.read_segment(oa.SOURCES["external"][2]) if overhead is None else overhead
            frames = overhead[t0:t1 + 1]
        folder = frames_dir / f"{item['id']:02d}"
        folder.mkdir(exist_ok=True)
        for k, frame in enumerate(frames):
            draw(frame, item["events"]).save(folder / f"{k:02d}.jpg", quality=72)
        print("item", item["id"], item["dataset"], item["shot"], item["set"], len(frames), "frames", flush=True)
    public = [{"id": it["id"], "frames": it["window"][1] - it["window"][0] + 1, "events": [describe(e, n) for n, e in enumerate(it["events"])]} for it in items]
    (OUT / "review" / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(public, ensure_ascii=False)), encoding="utf-8")
    key = {"primary": list(PRIMARY), "seed": SEED, "items": items}
    (OUT / "key.txt").write_text(base64.b64encode(json.dumps(key, ensure_ascii=False).encode("utf-8")).decode("ascii"), encoding="utf-8")
    counts = {}
    for it in items:
        counts[(it["dataset"], it["shot"], it["set"])] = counts.get((it["dataset"], it["shot"], it["set"]), 0) + 1
    print(len(items), "items;", sum(p["frames"] for p in public), "frames;", {f"{k[0]} {k[1]} {k[2]}": v for k, v in sorted(counts.items())})


if __name__ == "__main__":
    main()
