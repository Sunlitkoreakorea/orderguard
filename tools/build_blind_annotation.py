from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orderguard import probe_video, decode_rgb
from guarded_detector import evaluate_frames
from evaluate_benchmark_outputs import input_group


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_predictions(directory: Path) -> None:
    path = directory / "predictions_lock.json"
    prediction_hash = sha(directory / "machine_predictions.json")
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["machine_predictions_sha256"] != prediction_hash:
            raise RuntimeError("machine predictions changed after annotation lock")
        return
    status = json.loads((directory / "human_validation_status.json").read_text(encoding="utf-8"))
    if status["completed_human_reviews"] != 0:
        raise RuntimeError("predictions must be locked before human reviews")
    path.write_text(json.dumps({"bundle_id": status["bundle_id"],
        "machine_predictions_sha256": prediction_hash,
        "public_manifest_sha256": sha(directory / "public_manifest.json"),
        "locked_at_utc": datetime.now(timezone.utc).isoformat(), "completed_reviews_at_lock": 0}, indent=2), encoding="utf-8")


def repack_reviewer_packet(directory: Path) -> Path:
    status = json.loads((directory / "human_validation_status.json").read_text(encoding="utf-8"))
    if status["completed_human_reviews"]:
        raise RuntimeError("do not alter reviewer material after completed reviews")
    public = directory / "reviewer"
    target = directory / "reviewer_packet.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for path in sorted(public.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(public))
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("reviewer ZIP corrupt")
        if any("prediction" in name or "private" in name for name in archive.namelist()):
            raise RuntimeError("blinding leak in reviewer packet")
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new annotation directory")
    public = args.output / "reviewer"
    public.mkdir(parents=True)
    source = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    seen = set()
    for scene in source["scenes"]:
        for model in ("neural_rife_v46", "neural_ifrnet_gopro", "neural_cain"):
            key = (model, input_group(scene))
            if key in seen:
                continue
            seen.add(key)
            groups[(model, scene["geometry_variant"], scene["input_identifiable"])].append(scene)
    rng = random.Random(20261104)
    selected = []
    for (model, variant, control), scenes in sorted(groups.items()):
        for scene in rng.sample(scenes, 2):
            selected.append((model, scene))
    rng.shuffle(selected)
    public_clips, private, predictions = [], [], []
    for ordinal, (model, scene) in enumerate(selected, 1):
        video = args.benchmark / scene["scene_id"] / "outputs" / f"{model}.mp4"
        video_hash = sha(video)
        opaque = hashlib.sha256(("blind-orderguard-20261104:" + video_hash).encode()).hexdigest()[:8]
        clip_id = f"clip_{ordinal:02d}_{opaque}"
        info = probe_video(video)
        if (info.width, info.height, info.fps, info.frame_count) != (640, 360, 80, 33):
            raise RuntimeError("unexpected annotation video dimensions/timing")
        frames = decode_rgb(video, info)
        assets = public / "assets" / clip_id
        assets.mkdir(parents=True)
        for index, frame in enumerate(frames):
            Image.fromarray(frame).save(assets / f"{index:03d}.png")
        public_clips.append({"clip_id": clip_id, "frame_count": info.frame_count, "fps": info.fps,
            "direction": scene["direction"], "center_line_x": scene["finish_x"] - scene["direction"] * scene["object_radius"]})
        private.append({"clip_id": clip_id, "model": model, "geometry_variant": scene["geometry_variant"],
            "control": scene["input_identifiable"], "input_group": input_group(scene),
            "source_scene": scene["scene_id"], "source_video_sha256": video_hash})
        predictions.append({"clip_id": clip_id, "result": evaluate_frames(frames, fps=info.fps,
            finish_x=scene["finish_x"], radius=scene["object_radius"], direction=scene["direction"])})
        print(f"blind_clip={ordinal}/{len(selected)}", flush=True)
    bundle_id = hashlib.sha256(json.dumps(private, sort_keys=True).encode()).hexdigest()[:24]
    manifest = {"schema_version": 1, "bundle_id": bundle_id, "clips": public_clips}
    (public / "annotation_data.js").write_text("window.ANNOTATION_DATA=" + json.dumps(manifest) + ";\n", encoding="utf-8")
    for name in ("index.html", "app.js", "style.css"):
        shutil.copy2(ROOT / "annotation-template" / name, public / name)
    (args.output / "public_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "private_mapping.json").write_text(json.dumps(private, indent=2), encoding="utf-8")
    (args.output / "machine_predictions.json").write_text(json.dumps({"bundle_id": bundle_id,
        "detector_sha256": sha(ROOT / "src/guarded_detector.py"), "predictions": predictions}, indent=2), encoding="utf-8")
    (args.output / "human_validation_status.json").write_text(json.dumps({"status": "awaiting_two_independent_human_reviews",
        "completed_human_reviews": 0, "human_validation_completed": False,
        "bundle_id": bundle_id, "clips_per_reviewer": len(selected), "objects_per_reviewer": len(selected)*2}, indent=2), encoding="utf-8")
    lock_predictions(args.output)
    (public / "읽어주세요.txt").write_text(
        "압축을 모두 풀고 index.html을 열어 주세요.\n"
        "각 검토자는 별도 브라우저 프로필 또는 파일 사본에서 서로의 답을 보지 않고 판독해 주세요.\n"
        "검토자 ID는 reviewer_A, reviewer_B처럼 서로 다르게 입력합니다.\n"
        "각 영상의 빨강/파랑을 모두 판독하고 직접 판독 확인란을 체크한 뒤 완료 파일을 내보내 주세요.\n"
        "두 JSON 파일을 담당자에게 전달합니다. 중간 저장 파일은 최종 검증에 사용할 수 없습니다.\n"
        "모델 정보/자동 예측값을 찾아보지 마세요. 이 판독은 물체 중심이 청록 보조선을 지나는 시점을 확인합니다.\n",
        encoding="utf-8")
    packet = repack_reviewer_packet(args.output)
    print(f"bundle={bundle_id} clips={len(selected)} packet_bytes={packet.stat().st_size}")


if __name__ == "__main__":
    main()
