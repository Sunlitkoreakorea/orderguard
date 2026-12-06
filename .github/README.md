> This repository holds the code snapshot submitted with the IMLO report (24 Nov 2026) and, in `verification-files/`, the verification files the report cites as its supplement. Run `python verification-files/verify.py` to recompute the cited counts. Korean working notes: [README.md](https://github.com/Sunlitkoreakorea/orderguard/blob/main/README.md).

# OrderGuard: when can the event order in AI-interpolated video be trusted?

Code and result files for the IMLO report. This file documents the code only; it is not the
report. It was drafted with an AI coding assistant (see the AI-use note in the report and
`IMLO_development.md`). Most working notes in this archive are in Korean; the tables in
`trust-study/*/결과.md` are numeric and can be read without the text.

## Question

Frame interpolation models (RIFE, IFRNet, CAIN) invent the frames between the recorded ones.
When two events happen close together, can the order shown in the interpolated video be
trusted, and can that be decided from the recorded frames alone, before any interpolation?

## The check (src/trust_guard.py)

- Tier 1: a recorded frame in which one event has clearly happened and the other clearly has
  not (position margin 1.5 px synthetic, 2 px real) fixes the order for any interpolator that
  keeps the recorded frames.
- Tier 2: a bound that assumes smooth motion. It judges the true order, not what the output shows.

## Studies (each folder has PROTOCOL.md, a freeze of file hashes made before the run, records, 결과.md)

| Folder | What | Main tool |
|---|---|---|
| `trust-study/holdout` | synthetic two-ball scenes, 120 held-out scenes, pre-registered | `tools/run_trust_study.py`, `tools/analyze_trust_study.py` |
| `trust-study/real` | slow-motion Newton's cradle (dense frames are the truth) | `tools/run_real_cradle.py`, `tools/analyze_real_cradle.py` |
| `trust-study/carom` | ordinary 30 fps carom billiards, thinned to 15 / 7.5 / 5 fps | `tools/run_real_carom.py`, `tools/analyze_real_carom.py` |
| `trust-study/quality` | the check on poorer copies of the recorded frames (24 conditions) | `tools/run_carom_quality.py` |
| `trust-study/verifier` | learned ball verifier, leave-one-camera-shot-out | `tools/run_verifier_study.py` |
| `trust-study/external` | a second billiard video, nothing tuned on it | `tools/run_external_check.py` |
| `trust-study/evidence-review` | a person checks the one frame a certification rests on | `tools/make_evidence_review.py`, `tools/score_evidence_review.py` |
| `trust-study/models` | a third model family (CAIN, no optical flow); first run void, see its PROTOCOL.md | `tools/run_model_extension.py` |
| `trust-study/models-holdout` | CAIN on the synthetic holdout, added after the holdout was frozen (same scenes and scoring code) | `tools/run_holdout_cain.py` |
| `trust-study/tool-end-to-end` | the user-facing check run as one command on thinned recordings, its stated orders judged against the 30 fps video | `tools/orderguard_check.py`, `tools/run_tool_end_to_end.py` |
| `trust-study/human-truth` | a person reads the order of 60 sampled event pairs from the original frames, blind to the tool and the tracker; compared with the tool's outcome | `tools/make_human_truth.py`, `tools/score_human_truth.py`, `tools/describe_human_truth.py` (post hoc) |
| `trust-study/second-tracker` | the tool's stated orders scored again against a second tracker that measures balls by their outline (plan frozen before the run; a post hoc check is kept apart) | `tools/shape_tracker.py`, `tools/run_second_tracker.py`, `tools/describe_second_tracker.py` |
| `trust-study/adoption-compare` | post hoc: counts and processing time of two reporting rules on the same thinned recordings (adopt the interpolated output when the two crossings are one frame apart, or require a separating kept frame) | `tools/compare_adoption_rules.py` |
| `trust-study/order-ambiguity` | post hoc, no network run: inputs whose two events fall between the same two kept frames, a second motion with pixel-identical kept frames and the opposite order, and how often three models agree on a wrong order | `tools/describe_order_ambiguity.py` |
| `trust-study/fps-rule` | post hoc check of the frame-rate rule on the carom records | `tools/check_fps_rule.py` |
| `trust-study/order-aware-probe` | exploratory: event timing from four recorded frames | `tools/probe_order_aware.py` |
| `trust-study/order-aware` | prototype: RIFE output re-timed per ball from four recorded frames, paired with plain RIFE on the same cases | `tools/run_order_aware.py` |

Post hoc tools (written after results were seen, labelled as such in their docstrings):
`describe_trust_errors.py`, `check_carom_tracking.py`, `describe_quality_errors.py`,
`describe_model_frames.py`, `describe_order_aware.py`, `describe_tool_end_to_end.py`, `time_orderguard_check.py`, the `plot_*.py` figure scripts.
`plot_paper_figures.py`, `plot_report_figures.py`, `make_final_figures.py` and `plot_order_aware.py --paper`
redraw existing results at report size (6.5 in wide, 8 pt); they read the result files and add no numbers.
The four figures used in the report are in `trust-study/report-figures/`.

## Reproducing

```
pip install -r requirements.txt          # Python 3.12; ffmpeg must be on PATH
python -m unittest discover -s tests
```

Not in this archive (size / licence), needed to rerun the model stages:

- Interpolation executables by nihui (GitHub): `rife-ncnn-vulkan` 20221029 (model rife-v4.6),
  `ifrnet-ncnn-vulkan` 20220720 (IFRNet_GoPro), `cain-ncnn-vulkan` 20220728, unpacked under
  `vendor/rife/`, `vendor/ifrnet/`, `vendor/cain/`. SHA-256 of the executables are in the freeze files.
- Videos from Wikimedia Commons:
  - "Newton's cradle slo mo" by Nigos, CC BY-SA 3.0 -> `trust-study/real/source/newtons_cradle_slo_mo.webm`
    (sha256 5edaa9f9...15808d)
  - "Carom billiards" by billclub, CC BY 3.0 -> `trust-study/carom/source/carom_billiards.webm`
    (sha256 4400a0b8...dd9216)
  - "(ENG) 당구 여신 차유람 ... (운동뭐하니-) Ep.05" by 힙으뜸, CC BY 3.0 ->
    `trust-study/external/source/replay_video.webm` (sha256 f5d7daa8...b3420d)

A tool that needs one of these files stops with a message that names what is missing. `tools/project_files.py` holds what several tools share: where report material is written, the reader for the `.jsonl` records, and that message.

The archive itself is built with `python tools/package_imlo.py --output <archive.zip>`; it stops if a listed file is missing.

Everything that does not call a model runs from the archive alone, for example:

```
python tools/analyze_real_carom.py --input trust-study/carom
python tools/run_carom_quality.py report
python tools/run_verifier_study.py report
python tools/run_model_extension.py report
python tools/check_fps_rule.py
python tools/probe_order_aware.py
python tools/run_order_aware.py report
python tools/describe_order_aware.py      # without the carom video it skips the camera-motion split
python tools/score_evidence_review.py
python tools/make_number_table.py
```

The exact commands for the model stages are in `README.md` (Korean, commands are plain).
Hardware used: Snapdragon X laptop (Adreno X1-85 GPU), Windows 11 ARM64.

## Notes for a reader checking the numbers

- A "case" is one event pair x one kept-frame interval x one sampling phase. Cases from the same
  pair, collision or scene are not independent; the result files also give the number of distinct
  pairs / collisions / scenes.
- `trust-study/models/v1_invalid/` holds a first run that was thrown out: the CAIN executable
  writes black frames for frame sizes that are not multiples of 64. The fix and what had been
  seen before it are written down in `trust-study/models/PROTOCOL.md`.
- `tools/evidence_review_template.html` is the page template that `make_evidence_review.py`
  fills in; `trust-study/evidence-review/review.html` is the page the reviewer used and
  `key.txt` its answer key (base64 JSON).
- The `.pkl` files are the trained ball verifiers (scikit-learn 1.9.0); `.npy` files are measured
  ball positions and gap series.
- `trust-study/order-aware/*/positions/*.npz` hold, for every recording, the ball positions the
  frozen tracker read in the kept frames (`input`), in plain RIFE's frames (`base`) and in the
  re-timed frames (`output`). They were saved while the frozen run code was reading the frames, so
  `run_order_aware.py report` needs no model. `dev_check.json` is the pipeline check on the camera
  shot that no study uses (frames 0-250 of the carom video).
