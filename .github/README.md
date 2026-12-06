# OrderGuard

The frame interpolation models we tested (RIFE, IFRNet and CAIN) make up the frames between the ones a camera recorded. When two events happen close together, the interpolated video can show them in the wrong order. This repository has the code and records behind our IMLO 2026 report, which asks when the recorded frames alone are enough to settle that order.

The check is in `src/trust_guard.py`. It looks for a recorded frame in which one event has clearly happened and the other has not, with a margin of 1.5 px on synthetic scenes and 2 px on real video. If there is such a frame, any interpolator that keeps the recorded frames has to show the same order. A second test assumes smooth motion and bounds the true order of the two events.

## Files

- `src/` and `tools/` hold the check and the scripts that ran each study.
- `trust-study/` has one folder per study. Each folder has a `PROTOCOL.md`, a freeze file with hashes taken before the run, the raw records, and a results table in `결과.md`. The notes are in Korean, but the tables are plain numbers.
- `verification-files/` is the supplement the report cites. Its `verify.py` checks the file hashes and recomputes the counts quoted in the report.
- `tests/` has the unit tests.

`README_EN.md` lists every study folder with the script that produced it. `README.md` is the longer Korean version and has the exact commands for the model runs.

## Running it

```
pip install -r requirements.txt    # Python 3.12, ffmpeg on PATH
python -m unittest discover -s tests
python verification-files/verify.py
```

None of these need the models or the videos. To rerun the interpolation itself you need files we could not include here:

- nihui's ncnn-Vulkan builds of RIFE (20221029, model rife-v4.6), IFRNet (20220720, IFRNet_GoPro) and CAIN (20220728), unpacked under `vendor/rife/`, `vendor/ifrnet/` and `vendor/cain/`. The freeze files record their SHA-256 hashes.
- Three videos from Wikimedia Commons: "Newton's cradle slo mo" by Nigos (CC BY-SA 3.0), "Carom billiards" by billclub (CC BY 3.0), and "(ENG) 당구 여신 차유람 ... (운동뭐하니-) Ep.05" by 힙으뜸 (CC BY 3.0). The URLs and hashes are in the protocols. A tool that needs a missing file stops and names it.

We ran everything on a Snapdragon X laptop (Adreno X1-85 GPU) with Windows 11 ARM64.

## AI use

An AI coding assistant helped write the code and drafted this README. `IMLO_development.md` (in Korean) records what it did.
