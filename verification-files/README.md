# OrderGuard Verification Files

Seo June Lee and Minki Shin, Korean Minjok Leadership Academy  
24 November 2026

This supplement includes the archived records used in the paper, the experimental protocols, the scripts that generated the checks, and the archived report described under Coverage and Replay Review. The studies reuse recordings and event pairs across conditions. The sample HTML contains annotated carom frames from “Carom Billiards” by billclub (CC BY 3.0), available at https://commons.wikimedia.org/wiki/File:Carom_billiards.webm.

Unzip the files into a directory and run `python verify.py` with Python 3. The program checks the packaged file hashes and recomputes the cited counts and timing medians from the archived records and summaries. Rerunning the original inference requires the source recordings, model weights, and additional dependencies in the project. The timing measurement and the offline rescoring used different event-pair sets.

- Synthetic results and the ambiguity analysis: `trust-study/holdout`, `trust-study/models-holdout`, and `trust-study/order-ambiguity`.
- Tracking and replay coverage: `trust-study/verifier`, `trust-study/second-tracker`, and `trust-study/tool-end-to-end`. Open `trust-study/tool-end-to-end/sample_report.html` for the 424-pair example.
- Separate human reviews: `trust-study/evidence-review` and `trust-study/human-truth`. The original two-panel graph appears in `figures/coverage-and-marker-review.png`.
- Retiming and frame sampling: `trust-study/order-aware` and `trust-study/fps-rule`.
- Matched timing records and rule comparisons: `trust-study/adoption-compare`.

## Post hoc checks added in this edition

`reanalysis/decision_rows.json` lists the 17 color-reference errors from the previously analyzed output rule and their matches against both outline tracks. The primary cross-check uses the outline tracker fixed before its original evaluation. The supplementary sensitivity check permits incomplete tracks and uses a later, relaxed outline tracker for carom. That check could score 16 of the 17 cases and agreed with the color reference in all 16. The full-track check scores only five. Both trackers use the same footage.

The frame-rate comparison matches each four-frame sample to a two-frame sample that includes all its original frames. The higher-rate phase is the lower-rate phase modulo 2. It scores the same catalogued event pairs in both sets and uses the source-frame criterion from the frozen benchmark. The cases repeat by phase and may use the same denser sample more than once. No new recordings or human reviews were performed. The earlier frame-rate summary also documents that all 25 failures among 1,419 assessable cases with a theoretically adequate separating window had incomplete tracks.

To reconstruct both checks against the original records, put `reanalysis/rebuild.py` in a convenient location and run `python rebuild.py PATH_TO_ORDERGUARD OUTPUT_JSON` with the project dependencies. The source file hashes appear at the top of `decision_rows.json`. The default `python verify.py` check recomputes counts from the packaged decision rows and requires only the standard library.

November 30 edition: start with review/Methods_and_Results.md for the revised paper's counts, protocols, and additional checks.
