"""All 24 dense-input neural clips for a new, blinded technical annotation round."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil

from PIL import Image

from build_blind_annotation import lock_predictions, repack_reviewer_packet
from run_density_followup import MODELS, ROOT
from run_neural_benchmark import sha256
from orderguard import decode_rgb, probe_video
from frame_quality import full_black_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.benchmark.resolve(), args.output.resolve()
    if output.exists():
        parser.error("new annotation directory required")
    scenes = {s["scene_id"]: s for s in json.loads((root / "manifest.json").read_text(encoding="utf-8"))["scenes"]}
    runs = json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))["runs"]
    selected = [r for r in runs if r["stride"] == 2 and r["model"] in MODELS]
    if len(selected) != 24 or {(r["scene_id"], r["model"]) for r in selected} != {(s, m) for s in scenes for m in MODELS}:
        raise ValueError("all 24 dense neural outputs required, without outcome selection")
    # In these scenes even empty background is nonblack. Reject invalid frames
    # before creating a new packet, rather than asking a human to review them.
    for run in selected:
        video = root / run["video"]
        info = probe_video(video)
        black = full_black_indices(decode_rgb(video, info))
        if black:
            raise ValueError(f"invalid full-black frames: {run['scene_id']} {run['model']} {black}; repair execution before packaging")
    plan = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
    if sha256(ROOT / "src/guarded_detector.py") != plan["source_hashes"]["src/guarded_detector.py"]:
        raise ValueError("detector changed")
    random.Random(2026110217).shuffle(selected)
    public = output / "reviewer"
    public.mkdir(parents=True)
    clips, private, predictions = [], [], []
    for i, run in enumerate(selected, 1):
        video, scene = root / run["video"], scenes[run["scene_id"]]
        digest = sha256(video)
        if digest != run["video_sha256"]:
            raise ValueError("source video changed")
        clip_id = f"dense_{i:02d}_" + hashlib.sha256(("density-annotation-v1:" + digest).encode()).hexdigest()[:8]
        info = probe_video(video)
        if (info.width, info.height, info.fps, info.frame_count) != (640, 360, 80, 33):
            raise ValueError("unexpected video timing")
        directory = public / "assets" / clip_id
        directory.mkdir(parents=True)
        for index, frame in enumerate(decode_rgb(video, info)):
            Image.fromarray(frame).save(directory / f"{index:03d}.png")
        clips.append({"clip_id": clip_id, "frame_count": 33, "fps": 80,
            "direction": scene["direction"], "center_line_x": scene["finish_x"] - scene["direction"] * scene["object_radius"]})
        private.append({"clip_id": clip_id, "model": run["model"], "source_scene": run["scene_id"],
            "source_video_sha256": digest, "source_video": str(video), "input_frames": 17})
        predictions.append({"clip_id": clip_id, "result": run["detection"]})
    bundle_id = hashlib.sha256(json.dumps(private, sort_keys=True).encode()).hexdigest()[:24]
    manifest = {"schema_version": 1, "bundle_id": bundle_id, "clips": clips}
    for name in ("index.html", "app.js", "style.css"):
        shutil.copy2(ROOT / "annotation-template" / name, public / name)
    (public / "annotation_data.js").write_text("window.ANNOTATION_DATA=" + json.dumps(manifest) + ";\n", encoding="utf-8")
    (output / "public_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "private_mapping.json").write_text(json.dumps(private, indent=2), encoding="utf-8")
    (output / "machine_predictions.json").write_text(json.dumps({"bundle_id": bundle_id,
        "detector_sha256": sha256(ROOT / "src/guarded_detector.py"), "predictions": predictions}, indent=2), encoding="utf-8")
    (output / "human_validation_status.json").write_text(json.dumps({"status": "awaiting_single_reviewer_technical_annotation",
        "completed_human_reviews": 0, "human_validation_completed": False, "bundle_id": bundle_id,
        "clips_per_reviewer": 24, "objects_per_reviewer": 48}, indent=2), encoding="utf-8")
    lock_predictions(output)
    (public / "읽어주세요.txt").write_text(
        "새 자료의 측정 가능성 판독입니다. 이전 완료 파일을 불러오지 마세요.\n"
        "검토자 한 분이 24개 영상의 빨강/파랑 48개 물체를 판독합니다.\n"
        "압축을 모두 풀고 index.html을 여세요. ID는 이전과 같은 001을 써도 됩니다.\n"
        "중심이 청록색 보조선을 처음 지나는 마지막 확실한 통과 전 / 첫 확실한 통과 후 프레임을 표시합니다.\n"
        "측정 불가이면 이중상 / 소실 / 기타 불확실을 선택하고 시간을 추측하지 마세요.\n"
        "범위를 억지로 좁히지 마세요. 모델명 / 자동 예측값 / 연구자용 결과는 판독 전에 보지 마세요.\n"
        "마지막 확인란을 체크하고 완료 JSON을 내보내 주세요. 이 묶음은 본실험이 아닌 기술 판독 자료입니다.\n",
        encoding="utf-8")
    packet = repack_reviewer_packet(output)
    (output / "selection_record.json").write_text(json.dumps({"purpose": "technical_annotation_only_not_behavioral_main_trial",
        "selection": "all 8 scenes x all 3 neural models at 17 input frames, including failures",
        "bundle_id": bundle_id, "source_freeze_sha256": sha256(root / "freeze.json"),
        "reviewer_packet_sha256": sha256(packet), "expected_reviewers_for_current_stage": 1}, indent=2), encoding="utf-8")
    print(f"bundle={bundle_id} clips=24 objects=48 packet_bytes={packet.stat().st_size}")


if __name__ == "__main__":
    main()
