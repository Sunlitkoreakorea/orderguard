# OrderGuard Verification Files

Seo June Lee and Minki Shin | Korean Minjok Leadership Academy | 30 November 2026

This supplement supports the revised school research paper. The existing protocols, recorded outputs, previous evidence checks, and example HTML report remain in their prior paths. The November 30 checks and the corresponding extensions to the manuscript are documented below. Run `python verify.py` to check the packaged data and reproduce reported counts from the summaries and derived rows.

## Counting units and denominators

| Analysis | Counting unit and source |
|---|---|
| Synthetic holdout | 120 simulated scenes, each sampled at three rates. One case is a scene and input rate. Model-specific readable outputs decide the denominator in each rule. |
| Cradle video | 23 usable gap-threshold pairs from eight impacts of one clip. Source scores refer to the playback time base. The actual capture rate was unavailable. |
| Carom catalogue and degraded clips | The 425 fixed pairs include 420 line-crossing pairs and five collision-related pairs over four shots of one recording. Sampling at intervals of 2, 4, and 6 frames with all offsets gives 12 cases per pair. One quality condition contains 5,100 cases. The crossing-only catalogue contains 5,040 cases. |
| Carom example report | 424 pairs were found by the tool in one sampled clip. The tool reported an order for 150, withheld 32 for lack of a separating frame, and flagged 242 for a backward track. This set differs from the fixed 425-pair catalogue. |
| Carom tool totals | The tool withheld orders for 61.2% of 13,891 self-detected pairs across the full replay tests. Against the fixed catalogue of crossing pairs, it reported 2,204 of 5,040 cases (43.7% reported and 56.3% without a report on that denominator). |
| Overhead catalogue and degraded clips | 105 fixed pairs (103 line-crossing and two collision-related) in one shot. All twelve offsets and spacings give 1,260 cases per quality condition and 1,236 crossing-only cases. The separate 25-condition quality experiment yielded 12,044 color-tracker reports. |
| Overhead tool totals | 3,248 pairs detected by the tool, 1,928 reports, and 254 distinct reported grid-line pairs. The 737 reports on fixed catalogue crossing cases are a subset of its output. The 40.6% withholding rate uses the self-detected denominator. |
| Evidence frames | One kept frame attached to each report. Repeat appearances of the same pair in different samplings can have different evidence frames. |

File anchors: `trust-study/tool-end-to-end/summary.json`, `trust-study/verifier/summary.json`, `trust-study/second-tracker/summary.json`, and the associated frozen records. Counts are descriptive because offsets, model runs, and degraded versions reuse the same recordings.

## What was fixed and when

| Analysis | Fixed before the stated run or reading | Data already seen / provenance |
|---|---|---|
| Synthetic holdout | Definitions, 1.5 px position margin, 120 scenes, motion families, 2-80 ms gap range, input rates and scoring before the holdout execution | Separate development and stress-pilot inputs had been seen. See `trust-study/PROTOCOL.md` and `trust-study/freeze.json`. |
| CAIN extension | Preserve the same inputs and scoring, check retained frames, pad to multiples of 64, and recursively insert midpoints before executing CAIN on the 120 scenes | RIFE and IFRNet holdout results and CAIN results on recorded video had been seen. See `trust-study/models-holdout/PROTOCOL.md`. |
| Recorded-video marker rule | 2 px margin, given the 0.96 px 99th-percentile same-tracker straight-roll residual, and a backward-motion rejection at a step larger than twice the margin | The jitter check used the color tracker on the development/reference recording, so it gives a repeatability measure rather than an independent accuracy bound. The cradle and carom protocols document the settings. |
| Quality and verifier | Four resolutions, three compression settings, two exposure conditions, 0.9 primary and 0.5 secondary thresholds, and held-out carom shots defined before evaluation | Training used labeled examples from the other shots, including degraded variants. Labels relied on the original 1080p color tracks, averaged across the exposure window where applicable. Candidate counts and held-out AUC are in `trust-study/verifier/training.json` and `summary.json`. |
| Verifier with complete tracks | Added after observing the 43 disagreements at threshold 0.9 | The same condition sets were rescored. Figure S1 and the final row of the manuscript quality table are post hoc. |
| Outline comparison | 80% detection, a 50% minimum scorable share, and tolerance 0.18 ball radii before replay audit | Development data informed the tolerance. The fixed-camera overhead clip was the primary target. The camera-moving carom clip was secondary. See `trust-study/second-tracker/PROTOCOL.md`. |
| Human readings | Fixed sets and criteria before either study researcher read them | The 40-still marker study used 20 reference-matching and 20 reversed reports balanced by condition. The 60-pair study drew 30 from the catalogue and 30 from reports, 12 per shot, excluded the 40 example report pairs, and used a two-frame minimum between human marks. Both studies used a single internal reader per study. |
| Ambiguity, cross-reference and marker-margin checks, and denser sampling | Post hoc | These checks use archived inputs. They do not constitute fresh model inference or an unseen-venue test. |

The constant-speed residual does not capture spatial bias. The outline and color centers differed by 2-3 px in the development checks and by a median 8.84 px on the patterned overhead white ball. No white-ball pairs received an order in the overhead report set. In the original resolution experiments the margin is 2 working-image pixels regardless of resolution, mapped into the reference crop coordinates for comparison. The new margin sweep fixes the existing 4 px backward-motion cutoff and varies only the separation test. It reproduces the original 2 px outcomes before sweeping and uses preserved input tracks from the RIFE runs. Reported matches and zero disagreements in this sweep use the color reference.

## Recorded output checks

`audit.json` lists full model-by-video counts. Readable here means that both directed crossings could be assigned a strict order. The neural outputs use the archived output reader, which records its reasons for missing or nonmonotone tracks. The 30 fps source-support check reruns the 2 px separating-frame rule on the dense tracking reference. A qualifying frame establishes an order conditional on tracking, calibration, and timing assumptions. The resulting split describes source support for the estimated order. It does not remove tracker dependence.

In the RIFE carom plot, four disputed readouts failed a post hoc tracking check. The main comparison table reports all 21 unadjusted discrepancies for consistency. The raw denominators are also common-cohort checked in `audit.json`. For the output-rule comparison of 17 selected disagreements, three had a separating frame in the dense color track, while five were corroborated by the complete frozen outline tracks. These filters evaluate distinct properties. The other 14 lacked dense frame support under the stipulated rule, and the other 12 were unscorable by the complete outline check.

The outline comparison found 1,906 matching and 22 unresolved overhead reports. Carom had 2,208 matching, 3,169 unresolved, and eight contradictions from one pair that the outline tracker mislabeled. Using the full carom tracks, 75 reports lacked a matched crossing. The inconclusive carom result and three human disagreements are retained.

## Synthetic ambiguity and frame preservation

The fixed-gap continuous calculation intersects the second object's feasible crossing interval with the first object's feasible interval shifted earlier by the original absolute gap. It allows the ordering to reverse under bounded positive speeds. The 71 feasible cases count analytical existence. The 70 rendered, in-range checks also preserve pixels and pass the 240 fps output reader. The zero-margin check on the 79 other inputs uses exact analytic positions at retained sample times. It measures geometry and coverage, without assuming camera-specific accuracy.

The three neural methods each preserved their retained pixels in all 360 synthetic cases. RIFE, IFRNet, and CAIN returned 360, 357, and 360 readable outputs. The 357 inputs readable in all three gave 3, 3, and 4 order reversals, respectively. Only a subset of outputs had a separating input frame. Their zero reversals check the combined frame preservation, crossing, and tracking assumptions. This result does not establish a model error rate on new recordings.

## Deployment and timing

`trust-study/tool-end-to-end/sample_report.html` contains the example the paper describes. It illustrates how to inspect a cited frame, without measuring review accuracy or operator productivity. Using the one-reader median of 0.99 s per still for 150 independently checked stills gives 148.5 s. This is a workload estimate. Setup, switching between frames, and whole-clip manual review were not timed.

The benchmark used a 1530×956 crop, four lossless clips with 61 or 62 frames, Windows 11, a Snapdragon X Elite CPU and Adreno X1-85 GPU. Three runs for each input and method alternated method order. The reported times are medians of the four input medians. The non-interpolation estimate removes the measured interpolation component per input. It was not obtained by a second run with interpolation disabled. Machine information and per-run records are in `trust-study/adoption-compare`.

## Supplement figures and reproducibility

**Figure S1** is `figures/quality-by-resolution-exposure.png`. The panels show case coverage and color-reference disagreements across 24 degraded conditions. In each cell the third step, complete tracks, was specified after the initial verifier results.

`review/nov30_audit.py` reconstructs `review/audit.json` against the original project and dependencies. Invoke it with the project directory and an output JSON path. It reads frozen tracking coordinates and records. Source names and SHA-256 hashes are preserved in the JSON. `reanalysis/rebuild.py` reconstructs the earlier paired frame-rate and tracker cross-check. Neither reconstruction requires rerunning the interpolation networks.
