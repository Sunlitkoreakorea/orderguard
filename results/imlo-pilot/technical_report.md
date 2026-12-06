# IMLO technical pilot: VISTA-02 OrderGuard

Generated from actual model outputs. This file is a technical record, not a submission paper.

Ground-truth scenes: 32. Distinct ordered input pairs: 4.
Evaluated output/truth combinations: 224. Missing combinations: 0.
Human participants: none in this analysis. No claim about human error prediction is supported.

| Algorithm | Valid / total | Unique inputs | Mean absolute output gap (ms) | Gap > 12.5 ms | SSIM |
|---|---:|---:|---:|---:|---:|
| ffmpeg_blend (False) | 32/32 | 4 | 5.3097 | 0.0000 | 0.9754 |
| ffmpeg_dup (False) | 32/32 | 4 | 0.0000 | 0.0000 | 0.9805 |
| ffmpeg_mci_bidir (False) | 32/32 | 4 | 4.2760 | 0.0000 | 0.9774 |
| ffmpeg_mci_bilat (False) | 0/32 | 4 | NA | NA | 0.9835 |
| neural_cain (False) | 0/32 | 4 | NA | NA | 0.9090 |
| neural_ifrnet_gopro (False) | 32/32 | 4 | 8.8447 | 0.0000 | 0.9747 |
| neural_rife_v46 (False) | 0/32 | 4 | NA | NA | 0.9858 |

## Interpretation limits

Identical endpoints can admit opposite true event orders. A deterministic output cannot recover both. For symmetrically paired opposite truths, any strictly nonzero output order is wrong for half the truths by construction. A 50% reversal rate here is therefore not an empirical discovery about model quality.

Absolute output gap measures output commitment, not calibrated uncertainty or proven perceptual harm. The 12.5 ms threshold is one output frame, not an established human perception threshold. Sensitivity results include other thresholds.

Inputs, not ground-truth alternatives, are the independent grouping unit. No p-values or confidence intervals are reported for this small fixed pilot. Geometry variants are synthetic test cases, not human participants.

SSIM/PSNR use FFmpeg against encoded reference frames and include endpoints/background. They can be inflated by static pixels. They do not establish which output a viewer believes.

RIFE v4.6 / IFRNet GoPro / CAIN are older ncnn-Vulkan implementations, not current SOTA. CAIN uses recursive midpoints; other models use direct time queries. Model and inference schedule effects are confounded, so rankings must not be attributed to architecture alone.

The grouped split is fixed for future evaluation. Current tables describe all pilot data and do not claim untouched held-out validation. Any changes informed by these results require a new frozen test set.

Same-input consistency audit failures: 0.

## Detector coverage gate (95%)

- ffmpeg_blend: PASS (32/32). Passing coverage is not independent validation of crossing accuracy.
- ffmpeg_dup: PASS (32/32). Passing coverage is not independent validation of crossing accuracy.
- ffmpeg_mci_bidir: PASS (32/32). Passing coverage is not independent validation of crossing accuracy.
- ffmpeg_mci_bilat: FAIL (0/32). Passing coverage is not independent validation of crossing accuracy.
- neural_cain: FAIL (0/32). Passing coverage is not independent validation of crossing accuracy.
- neural_ifrnet_gopro: PASS (32/32). Passing coverage is not independent validation of crossing accuracy.
- neural_rife_v46: FAIL (0/32). Passing coverage is not independent validation of crossing accuracy.

## Reproducibility

Metrics SHA256: 1deb62a3f84ae9fc95a4ee8bb7d1aef4e3a283b82ee7ab6459ff8902dff19ce2
Scene manifest SHA256: b7045d46c9f8d3651616d2fd7ac50f7de1dbb1308b0f0d0f57e35330fa0d323c
