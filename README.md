# VISTA-02 OrderGuard

## 신뢰 조건 연구 (2026-11-02, trust-study)

질문을 "보간이 사건 순서를 뒤집는가"에서 "보간 영상의 사건 순서를 믿어도 되는 조건은 무엇이고, 원본 프레임만으로 그것을 자동 판별할 수 있는가"로 바꾼 후속 연구입니다. [연구 계획](trust-study/PROTOCOL.md) / [최종 결과](trust-study/연구결과_요약.md) / [관련 연구](trust-study/관련연구.md) / [개발 자료 결과](trust-study/dev/결과.md)를 확인할 수 있습니다.

```powershell
python -m unittest tests.test_trust_guard -v
python tools/run_trust_study.py --split holdout --output trust-study/holdout --work <OneDrive 밖 임시 폴더>
python tools/analyze_trust_study.py --input trust-study/holdout
python tools/build_trust_report.py --input trust-study/holdout --title "홀드아웃 결과"
python tools/plot_trust_figures.py --input trust-study/holdout
python tools/describe_trust_errors.py --input trust-study/holdout
python tools/plot_trust_mechanism.py --seeds 5107 5067 --stride 8 --work <임시 폴더> --output trust-study/holdout/fig_wrong_order_mechanism.png
python tools/check_order_trust.py original.mp4 --finish-x 320 --radius 18 --direction 1
```

`src/trust_guard.py`가 원본 프레임 인증 규칙, `tools/check_order_trust.py`가 원본 영상 한 개에 대한 사용 예시입니다. `describe_trust_errors.py` / `plot_trust_mechanism.py`는 홀드아웃 결과를 본 뒤 만든 사후 서술 도구입니다.

홀드아웃(120장면, 사전 고정) 결과: 원본 프레임 인증을 통과한 클립에서는 RIFE / IFRNet 모두 순서 오답이 0개였고, 원본만 보는 규칙이 두 모델의 오답(4개 / 3개)을 모두 걸러냈습니다. 오답은 선 근처 속도가 3~6배 바뀌는 스트레스 조건의 30 fps 입력에서만 나왔고, 이때 보간 출력은 원본 프레임을 직선으로 이은 추측과 같은 순서를 보였습니다.

실제 영상 확인(뉴턴의 요람 슬로모션, Wikimedia Commons, CC BY-SA 3.0, 사전 고정): 원본 인증 사례에서는 두 모델 모두 오답 0개였고, 미인증 사례에서는 모델마다 10개가 "반대쪽 공이 부딪히기 전에 떠나는" 장면을 보였습니다. [실제 영상 계획](trust-study/real/PROTOCOL.md) / [결과표](trust-study/real/결과.md)

```powershell
python tools/run_real_cradle.py fetch --video trust-study/real/source/newtons_cradle_slo_mo.webm
python tools/run_real_cradle.py truth --video trust-study/real/source/newtons_cradle_slo_mo.webm
python tools/run_real_cradle.py run --video trust-study/real/source/newtons_cradle_slo_mo.webm --work <OneDrive 밖 임시 폴더> --all-phases
python tools/analyze_real_cradle.py --input trust-study/real
```

일반 속도 실제 영상 확인(3쿠션 당구 30 fps, Wikimedia Commons "Carom billiards", 작성자 billclub, CC BY 3.0, 사전 고정)도 했습니다. 프레임을 솎아 15 / 7.5 / 5 fps로 만든 뒤 보간했습니다.
- 원본 인증 사례에서는 순서 오답이 RIFE 0 / 2114, IFRNet 0 / 1463이었습니다.
- 미인증 사례에서는 순서가 뒤집혀 보인 출력이 RIFE 21개, IFRNet 16개였습니다. 사후 점검으로 추적 오류 4개를 빼면 17개 / 16개입니다.
- 그중 "맞은 공이 맞기 전에 움직이는" 장면이 RIFE 4개, IFRNet 3개였습니다.

[계획](trust-study/carom/PROTOCOL.md) / [결과표](trust-study/carom/결과.md)

```powershell
python -m unittest tests.test_real_carom -v
python tools/run_real_carom.py truth --video trust-study/carom/source/carom_billiards.webm
python tools/run_real_carom.py inputs --video trust-study/carom/source/carom_billiards.webm
python tools/run_real_carom.py run --video trust-study/carom/source/carom_billiards.webm --work <OneDrive 밖 임시 폴더>
python tools/analyze_real_carom.py --input trust-study/carom
python tools/check_carom_tracking.py --video trust-study/carom/source/carom_billiards.webm --work <임시 폴더>
python tools/plot_real_carom.py --video trust-study/carom/source/carom_billiards.webm --pair 0 --stride 4 --phase 0 --work <임시 폴더> --output trust-study/carom/fig_carom_effect_before_cause.png
```

영상 파일은 https://commons.wikimedia.org/wiki/File:Carom_billiards.webm 에서 받아 `trust-study/carom/source/carom_billiards.webm`에 둡니다(SHA-256 `4400a0b8…`, 제출 zip에는 넣지 않음). `check_carom_tracking.py` / `plot_real_carom.py`는 결과를 본 뒤 만든 사후 점검 / 발표용 도구입니다.

원본 화질 실험(사전 고정, 보간 없음)에서는 같은 당구 영상의 남긴 프레임만 나쁘게 만들었습니다(해상도 4 x 압축 3 x 노출 2 = 24조건).
- 원본만 보는 판별이 반대 순서를 인증한 사례가 생겼습니다. 짧은 노출에서는 조건별 5100개 중 0~46개, 긴 노출에서는 33~133개였습니다.
- 원인은 모두 추적 오류였습니다(분류 불가 일부 포함). 이론이 틀린 사례는 없었습니다.

[계획](trust-study/quality/PROTOCOL.md) / [결과표](trust-study/quality/결과.md) / [사후 분석](trust-study/quality/사후분석.md)

```powershell
python -m unittest tests.test_carom_quality -v
python tools/run_carom_quality.py run --work <OneDrive 밖 임시 폴더>
python tools/run_carom_quality.py report
python tools/describe_quality_errors.py
python tools/plot_carom_quality.py --input trust-study/quality
```

학습 기반 공 판별기(사전 고정)도 시험했습니다. 그래디언트 부스팅으로 후보 덩어리가 진짜 공인지 판단하고, 촬영 구간 하나를 빼고 학습한 뒤 뺀 구간에서 시험했습니다.
- 판별기만 쓰면 반대 인증이 1,012건에서 43건으로 줄었습니다. 사전 주 기준인 0건은 실패입니다.
- "빈 프레임 없음" 규칙을 더하면 25개 화질 조건 전체에서 0건이었습니다(인증 32,765건). 인증 수는 짧은 노출 87%, 긴 노출 63%가 남았습니다.

[계획](trust-study/verifier/PROTOCOL.md) / [결과표](trust-study/verifier/결과.md)

```powershell
python -m unittest tests.test_verifier_study -v
python tools/run_verifier_study.py features --work <OneDrive 밖 임시 폴더>
python tools/run_verifier_study.py train --work <같은 폴더>
python tools/run_verifier_study.py run --work <같은 폴더>
python tools/run_verifier_study.py report
python tools/plot_verifier_study.py --input trust-study/verifier
```

외부 영상 확인(사전 고정)에서는 다른 당구장의 천장 카메라 리플레이를 썼습니다. Wikimedia Commons "(ENG) 당구 여신 차유람 당황시킨 대환장 당구 내기... (운동뭐하니-) Ep.05", 작성자 힙으뜸, CC BY 3.0입니다. 추적기, 사건 규칙, 판별기를 하나도 바꾸지 않았습니다.
- 원본 인증 사례의 순서 오답은 RIFE 0 / 696, IFRNet 0 / 695였습니다.
- 미인증 사례에서는 순서가 뒤집혀 보인 출력이 RIFE 1개, IFRNet 11개였습니다.
- 판별기 + 빈 프레임 없음의 반대 인증은 25조건 모두 0건이었습니다. 다만 이 영상에서는 고정 추적기도 0건이었습니다.

[계획](trust-study/external/PROTOCOL.md) / [결과표](trust-study/external/결과.md)

```powershell
python -m unittest tests.test_external_check -v
python tools/run_external_check.py truth
python tools/run_external_check.py train --features <run_verifier_study features 폴더>
python tools/run_external_check.py interp --work <OneDrive 밖 임시 폴더>
python tools/run_external_check.py quality --work <OneDrive 밖 임시 폴더>
python tools/run_external_check.py report
```

다른 계열 모델 확장(사전 고정, 수정 1회)에서는 광학 흐름을 쓰지 않는 CAIN을 세 실제 영상에 같은 기준으로 실행했습니다.
- 인증 사례 1707개에서 출력 오답은 0개였습니다. 미인증 사례에서는 CAIN도 순서를 뒤집어 보였고(요람 26개, 당구 4개), 출력 순서는 당구와 외부 영상에서 직선 추정과 99~100% 같았습니다.
- 첫 실행은 무효로 했습니다. CAIN 실행 파일이 64의 배수가 아닌 프레임 크기에서 검은 프레임을 내는 결함 때문입니다. 수정 기록은 계획 문서에 있고, 첫 실행 기록은 `trust-study/models/v1_invalid/`에 있습니다.

[계획과 수정 기록](trust-study/models/PROTOCOL.md) / [결과표](trust-study/models/결과.md)

```powershell
python -m unittest tests.test_model_extension -v
python tools/run_model_extension.py cradle --work <OneDrive 밖 임시 폴더>
python tools/run_model_extension.py carom --work <같은 폴더>
python tools/run_model_extension.py external --work <같은 폴더>
python tools/run_model_extension.py check --work <같은 폴더>
python tools/run_model_extension.py report
python tools/describe_model_frames.py --work <같은 폴더>
```

합성 홀드아웃에서 CAIN(2026-11-22, 실행 전 고정): 홀드아웃의 고정된 장면 코드에 CAIN만 바꿔 끼워 120장면 x 3간격을 실행했습니다. 가르는 프레임이 있는 출력 156개 중 뒤집힘 0개, 없는 출력 204개 중 5개였습니다. [계획](trust-study/models-holdout/PROTOCOL.md) / [결과](trust-study/models-holdout/결과.md)

```powershell
python -m unittest tests.test_holdout_cain -v
python tools/run_holdout_cain.py run --work <OneDrive 밖 임시 폴더>
python tools/run_holdout_cain.py report
```

사용자용 판별 도구(2026-11-22): 낮은 프레임률의 당구 영상과 학습된 판별기를 주면, 선 통과 사건 쌍마다 "순서 확인됨(근거 프레임)" 또는 "확인 안 됨(이유)"을 내고 근거 그림이 들어간 페이지를 만듭니다.

```powershell
python tools/orderguard_check.py --video <영상> --fps 7.5 --verifier trust-study/external/verifier_first_video.pkl --out <결과 폴더> --crop 470,330,980,620
```

이 도구를 솎은 녹화본 60개에 정답 없이 실행하고 30 fps 원본으로 채점했습니다(실행 전 고정). 말한 순서 7,313개 중 뒤집힘 0개, 없는 사건 0개였습니다. [계획](trust-study/tool-end-to-end/PROTOCOL.md) / [결과](trust-study/tool-end-to-end/결과.md)

```powershell
python -m unittest tests.test_orderguard_check -v
python tools/run_tool_end_to_end.py dev
python tools/run_tool_end_to_end.py run
python tools/run_tool_end_to_end.py report
python tools/describe_tool_end_to_end.py
python tools/time_orderguard_check.py --carom <촬영 구간 하나를 잘라 낸 파일> --overhead <같은 방식의 파일> --work <임시 폴더>
```

사람의 원본 프레임 판독과 대조(2026-11-22, 판독 전 고정): 도구 판정을 추적기와 무관한 기준으로 확인하려고, 사건 쌍 60개를 사람이 원본 프레임에서 직접 읽습니다. [계획](trust-study/human-truth/PROTOCOL.md) / 판독 페이지 `trust-study/human-truth/review/index.html`

```powershell
python -m unittest tests.test_human_truth -v
python tools/make_human_truth.py
python tools/score_human_truth.py
python tools/describe_human_truth.py   # 사후 분석: 판독 프레임과 추적기의 차이, 달랐던 문항의 확대 그림
```

결과(2026-11-22): 판독자 한 명, 미리 정한 기준 실패(45문항 중 반대 3). 사후 확인은 `trust-study/human-truth/사후확인.md`(판독할 사람은 판독 전에 열지 않음).

남긴 프레임이 순서를 정해 주지 못하는 입력(2026-11-22, 사후 분석, 신경망 재실행 없음): [결과](trust-study/order-ambiguity/결과.md)

```powershell
python tools/describe_order_ambiguity.py
```

두 번째 추적기(윤곽 기준)로 다시 채점(2026-11-22, 실행 전 고정): [계획](trust-study/second-tracker/PROTOCOL.md) / [결과](trust-study/second-tracker/결과.md) / [사후 확인](trust-study/second-tracker/사후확인.md)

```powershell
python -m unittest tests.test_second_tracker -v
python tools/run_second_tracker.py dev
python tools/run_second_tracker.py track
python tools/run_second_tracker.py score
python tools/run_second_tracker.py report
python tools/describe_second_tracker.py
```

보간 출력을 채택하는 방식과의 비교(2026-11-23, 사후 측정): [결과](trust-study/adoption-compare/결과.md)

코드 정리(2026-11-24): 여러 도구가 공통으로 쓰는 것(보고서 폴더 위치, .jsonl 읽기, 영상이나 모델 파일이 없을 때의 안내)은 `tools/project_files.py`에 있습니다. 제출용 ZIP은 `python tools/package_imlo.py --output <파일.zip>`으로 만듭니다.

```powershell
python tools/compare_adoption_rules.py table
python tools/compare_adoption_rules.py inputs --work <프로젝트 밖의 폴더>
python tools/compare_adoption_rules.py time --work <같은 폴더>
python tools/compare_adoption_rules.py report --work <같은 폴더>
```

순서 인식 방식 탐색(사후 탐색, 궤적 수준)에서는 앞뒤 네 장에서 속도가 바뀐 시점을 추정해 사건 시각을 예측했습니다. 당구의 미인증 사례에서 직선 방식의 순서 오답 40개가 23개로 줄었습니다. [결과](trust-study/order-aware-probe/결과.md) / `python tools/probe_order_aware.py`

순서 인식 재시간 보간 시제품(2026-11-20, 실행 전 고정)에서는 위 탐색을 실제 프레임으로 옮겼습니다. 앞뒤 네 장에서 공의 속도가 바뀐 시점을 추정하고, RIFE가 직선 위에 그린 공을 그 시점에 맞게 다시 그립니다.
- 다시 그린 공의 위치 오차 중앙값: 당구 2.7 px → 1.2 px, 외부 영상 4.2 px → 1.7 px. RIFE가 지운 빠른 공도 대부분 다시 보입니다.
- 원본이 순서를 정한 사례의 오답: 당구 0 / 2167, 외부 0 / 732(보증 유지).
- 당구 미인증 사례: 고친 사례 9개, 새로 틀린 사례 2개. 다만 고친 사례는 서로 다른 장면 3개에서 나왔고, 오답이 0이 되지는 않았습니다(11 / 1801). 카메라가 움직이는 구간과 한 구간에서 속도가 두 번 바뀌는 공에서는 효과가 없었습니다.

[계획](trust-study/order-aware/PROTOCOL.md) / [결과](trust-study/order-aware/결과.md)

```powershell
python -m unittest tests.test_order_aware -v
python tools/run_order_aware.py dev --work <OneDrive 밖 임시 폴더>
python tools/run_order_aware.py carom --work <같은 폴더>
python tools/run_order_aware.py external --work <같은 폴더>
python tools/run_order_aware.py report
python tools/describe_order_aware.py
python tools/plot_order_aware.py --work <같은 폴더>
```

영어로 된 코드 안내는 [README_EN.md](README_EN.md)에 있습니다.

프레임률 규칙 확인(사후 분석, 새 실행 없음)에서는 프레임률 표의 식을 당구 실험 기록과 대조했습니다.
- 식이 "항상 인증된다"고 한 1880개 사례 중 미인증은 30개였고, 그중 29개는 남긴 프레임에서 공을 찾지 못한 경우였습니다.
- 식이 "인증될 수 없다"고 한 84개 중 인증은 0개였습니다.

[결과](trust-study/fps-rule/결과.md)

```powershell
python -m unittest tests.test_fps_rule -v
python tools/check_fps_rule.py
```

근거 프레임 판독(사전 고정, 연구자 본인이 판독)에서는 화질 실험의 틀린 인증 20개와 맞은 인증 20개의 근거 프레임을 보여 줍니다. 사람이 추적 오류를 걸러낼 수 있는지 확인했습니다.
- 결과(2026-11-11): 틀린 인증 20개 중 판독 후 남은 것은 1개, 맞은 인증 중 잃은 것은 0개였습니다.
- 한 장 판단 시간은 중앙값 0.99초로, 사전 기준을 통과했습니다. `trust-study/evidence-review/review.html`을 브라우저로 열어 판독하고, 결과 파일을 같은 폴더에 넣은 뒤 채점합니다. [계획](trust-study/evidence-review/PROTOCOL.md)

```powershell
python tools/make_evidence_review.py --work <OneDrive 밖 임시 폴더>
python -m unittest tests.test_evidence_review -v
python tools/score_evidence_review.py
```

## 이중상 / 소실에 대한 개선판

`src/guarded_detector.py`는 모호한 후보와 넓은 시간 범위를 거절하는 별도 개선판입니다. 새 합성 영상 256개에서 검사했고, 실제 신경망 출력의 독립 사람 판독용 묶음을 준비했습니다. [개선 결과](results/guarded-v2/개선_검증결과.md) / [두 검토자용 절차](GUARDED_REVIEW_README.md)를 확인할 수 있습니다. 실제 사람 판독 결과 두 개가 들어오기 전에는 독립 주석 검증을 완료한 상태가 아닙니다.

검출 정확도 / 확대 자극 검증을 실행했습니다. [검증 결과](results/validation-20261102/검증결과.md) / [재현 절차](VALIDATION_README.md)를 확인할 수 있습니다. 정답 영상 108개 / 서로 다른 입력 쌍 24개 / 5개 방식의 조합 540개와 스트레스 영상 192개를 평가했습니다. 깨끗한 영상의 검출 정확도는 양호했지만 밝기 저하 / 짧은 소실 / 이중상에서 실패해 현재 검출기를 본실험용으로 검증 완료했다고 주장할 수 없습니다. 기존 검출기 소스를 변경하지 않고 한계를 측정했습니다.

2026-11-02부터 사람 대상 검증 이전에 완료할 수 있는 알고리즘 벤치마크 / 자동 순서 간격 측정 / 화질 지표 비교를 개발하고 있습니다. [ 개발 기록](_development.md)에 실행 명령 / 제출 전 남은 과제 / AI 지원 내역이 있습니다.

기존 benchmark-v2의 32개 정답 영상은 실제로 4개 입력 쌍을 공유합니다. 32개를 독립 표본으로 분석하면 안 됩니다. 새 보고서는 입력 해시로 집단을 묶고 동일 입력의 반대 정답에서 발생하는 필연적인 오답률과 경험적인 결과를 구분합니다. 현재 생성기는 선택적으로 기하 변형과 등속 대조군을 추가할 수 있습니다.

실제 비디오 프레임 보간(VFI) 출력이 사건의 시간 순서를 얼마나 왜곡하는지 자동으로 측정하고, 그 측정값이 사람의 고신뢰 오판을 예측하는지 검증하는 연구 패키지입니다.

## 연구 질문

> 입력 프레임만으로 두 사건의 순서를 확정하기 어려운 상황에서, 실제 VFI 알고리즘이 생성한 출력의 `반대 순서 강도`가 사람의 잘못된 순서 판단을 예측하는가?

이 연구는 "어떤 알고리즘이 영상 화질이 좋은가"를 묻지 않습니다. 기존 화질 지표로는 잘 드러나지 않는 사건 순서 보존 문제를 독립적으로 측정합니다.

## 핵심 변수

- 독립변수: 알고리즘 출력에서 자동 계산한 연속형 순서 오류 증거 `SOE`
- 단일 1차 결과: 정답과 반대되는 순서를 높은 확신으로 선택한 시행의 비율
- 비교 지표: PSNR/SSIM/LPIPS 또는 공개 VFI 품질 지표
- 검증 단위: 참가자와 자극을 모두 고려한 시행 단위 로지스틱 혼합모형

빨간 물체의 선 통과 시간을 \(t_R\), 파란 물체의 선 통과 시간을 \(t_B\)라고 하면 사건 간격은 다음과 같습니다.

\[
\Delta = t_B-t_R
\]

실제 고속 원본의 간격을 \(\Delta^*\), 보간 출력에서 검출한 간격을 \(\hat{\Delta}\)라고 할 때 연속형 순서 오류 증거는 다음과 같습니다.

\[
\mathrm{SOE}=-\operatorname{sign}(\Delta^*)\hat{\Delta}
\]

SOE가 양수이면 출력이 실제와 반대 순서를 보여 주고, 값이 클수록 반대 순서를 더 뚜렷한 시간 차로 보여 줍니다. 음수이면 실제와 같은 순서를 보여 줍니다. 반대 순서 강도 ODS는 \(\max(0,\mathrm{SOE})\)로 함께 보고합니다. 단위는 초이며 결과표에서는 밀리초로 변환합니다.

## 설계 원칙

1. 자극은 알고리즘 결과를 보기 전에 고정합니다. 기존 VISTA-01처럼 오답을 유도하도록 `conflict` 자극을 따로 만들지 않습니다.
2. 현재 합성 자극은 해석적으로 정한 사건시간과 80 fps 참조 영상을 사용합니다. 동일한 희소 입력 프레임을 RIFE v4.6 / IFRNet GoPro / CAIN / FFmpeg 기준선에 제공합니다. 240 fps 원본과 FILM / AMT는 향후 확장안이며 현재 실행 결과가 아닙니다.
3. 사건 간격, 운동 비선형성, 방향, 배경 복잡도, 가림을 사전 정의한 요인표로 변화시킵니다.
4. 알고리즘 출력의 물체 궤적에서 통과 시간을 자동 검출합니다.
5. 사람 실험에 사용할 자극은 SOE 구간별로 기계적으로 표집합니다. 사람 반응을 보고 자극을 고르지 않습니다.
6. 검출기 개발용 자극과 사람 예측 성능을 평가할 검증용 자극을 분리합니다.

## 분석 계획

1차 모형은 다음과 같습니다.

\[
\operatorname{logit}P(Y_{ij}=1)=\beta_0+\beta_1\mathrm{SOE}_j+u_i+v_j
\]

- \(Y_{ij}=1\): 참가자 \(i\)가 자극 \(j\)에서 실제와 반대 순서를 선택하고 확신도 기준 이상으로 응답
- \(u_i\): 참가자별 무작위 절편
- \(v_j\): 자극별 무작위 절편
- 1차 검정: 홀드아웃 자극에서 \(\beta_1>0\)인지 확인

SOE의 부호만 사용한 단순 순서 반전 지표를 기준모형에 넣고, SOE의 연속값이 추가 예측력을 갖는지도 검증합니다. 이 비교가 있어야 "틀린 순서를 보여 주니 사람이 틀린 것은 당연하다"는 순환적 설명을 피할 수 있습니다. 부가 분석에서는 SOE가 일반 화질 지표보다 오판을 더 잘 예측하는지 교차검증 AUC와 로그 손실로 비교합니다. SOE가 유의하지 않으면 "자동 순서 왜곡의 크기는 사람의 오판을 직접 예측하지 못한다"는 결론이 되며, 이것도 지표의 한계를 밝히는 유효한 결과입니다.

## 폴더

- `src/orderguard.py`: 영상에서 두 물체의 통과 시간을 검출하고 ODS를 계산합니다.
- `tools/generate_benchmark.py`: 알고리즘 결과를 보기 전에 고정하는 순서 벤치마크를 생성합니다.
- `tools/validate_benchmark.py`: 정답 영상에서 자동 검출 시간 오차가 1 프레임 미만인지 확인합니다.
- `tools/run_ffmpeg_pilot.py`: 로컬에서 재현 가능한 4개 FFmpeg 보간 모드의 기술 예비시험을 실행합니다.
- `tools/run_neural_benchmark.py`: 공식 ncnn-Vulkan 구현으로 RIFE/IFRNet/CAIN 출력을 생성합니다.
- `tools/evaluate_benchmark_outputs.py`: 알고리즘 출력 전체의 SOE/ODS를 계산합니다.
- `tools/evaluate_vista01.py`: 기존 VISTA-01 영상 전체를 자동 분석합니다.
- `tests/test_orderguard.py`: 시간 보간/순서 판정/오류 점수 단위시험입니다.
- `research_protocol.md`: 실제 알고리즘 실험과 사람 대상 검증의 실행 절차입니다.

## 현재 한계

현재 검출기는 통제된 빨강/파랑 물체 자극을 위한 색 분할 기반 원형입니다. 이것만으로 일반 실사 영상에 적용할 수 있다고 주장하지 않습니다. 첫 연구의 범위는 통제된 사건 순서 벤치마크에서 지표의 타당성을 검증하는 것입니다.

검출기가 결승선 부근에서 일시적으로 물체를 놓친 경우 최대 6프레임, 현재 80 fps 기준 75 ms까지만 양쪽 관측점을 연결합니다. 7프레임 이상 연속 검출이 끊기면 순서 점수를 억지로 만들지 않고 `산출 불가`로 기록합니다.

## 실행 예시

```powershell
python -m unittest discover -s tests -v
python tools/generate_benchmark.py --output benchmark --limit 4
python tools/validate_benchmark.py --benchmark benchmark
python tools/run_ffmpeg_pilot.py --benchmark benchmark
python tools/run_neural_benchmark.py --benchmark benchmark --vendor vendor
python tools/evaluate_benchmark_outputs.py --benchmark benchmark --output results/ffmpeg_pilot_metrics.csv
python tools/evaluate_vista01.py --spec ../ordertrace-experiment/tools/stimulus_spec.json --videos ../ordertrace-experiment/dist/assets/videos --output results/vista01_automatic_order_metrics.csv
```

FFmpeg와 세 신경망의 비교는 로컬 기술 예비시험입니다. 현재 구버전 모델의 결과를 "여러 최신 VFI 모델"의 성능으로 소개하면 안 됩니다. `tools/build__report.py`가 입력 집단별 요약과 화질 비교 / 한계 / 실행 환경을 생성합니다.




