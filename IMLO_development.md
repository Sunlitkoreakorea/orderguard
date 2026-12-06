# IMLO 개발 기록 / 제출 준비

이 파일은 연구 개발 기록입니다. 제출 논문이나 수상 가능성의 보증이 아닙니다.

## 연구 질문과 의의

동일한 두 입력 프레임과 양립하는 실제 사건 순서가 둘 이상일 때, 프레임 보간 모델이 하나의 순서를 얼마나 뚜렷하게 생성하는지 측정합니다. 주어진 입력으로 알아낼 수 없는 정답을 복원하지 못했다는 이유로 모델을 비난하지 않습니다. 대신 출력의 시간 간격, 측정 실패, 기존 화질 점수를 함께 제공해 출력 해석의 한계를 확인하는 시험 도구를 개발합니다.

직접 산출물은 합성 사건 순서 벤치마크 / 자동 통과시간 검출기 / 비교 실행 코드 / 입력 집단별 분석입니다. 사람의 고신뢰 오판 예측은 아직 검증되지 않았습니다. 절대 출력 간격은 모델의 확률적 확신이나 인간의 확신을 뜻하지 않습니다.

## 현재 데이터에서 발견한 중요한 제한

기존 benchmark-v2의 32개 정답 영상은 서로 다른 입력 쌍 4개를 공유합니다. 사건 간격과 실제 순서를 바꾸어도 입력이 같도록 설계했기 때문입니다. 결과는 4개의 입력 집단에 대한 기술 예비시험으로 해석합니다. 같은 입력의 반대 정답 쌍에서 비영 출력 순서는 필연적으로 절반에 대해 틀립니다. 따라서 순서 반전 50% 자체는 새로운 발견이 아닙니다.

새 생성기는 --variants로 물체 크기 / 이동 거리 / 기준선 위치를 바꾸고, --include-controls로 등속 운동 대조군을 추가합니다. 대조군은 등속 운동 가정하에서 순서를 추론할 수 있는 경우입니다. 임의의 운동을 허용하면 두 프레임만으로 정답이 유일해지는 것은 아닙니다. 합성 기하 변형의 수를 늘려도 실사 일반화나 사람 대상 검증을 대체하지 못합니다.

## 재현 순서

프로젝트 폴더에서 실행합니다. Python / requirements.txt의 패키지 / PATH의 ffmpeg와 ffprobe가 필요합니다. 신경망 비교에는 기존 vendor 폴더의 ncnn-Vulkan 실행파일과 모델이 필요합니다.

```powershell
python -m unittest discover -s tests -v
python tools/validate_benchmark.py --benchmark benchmark-v2
python tools/run_neural_benchmark.py --benchmark benchmark-v2 --vendor vendor
python tools/run_ffmpeg_pilot.py --benchmark benchmark-v2
python tools/evaluate_benchmark_outputs.py --benchmark benchmark-v2 --output results/imlo_pilot_metrics.csv --quality
python tools/build_imlo_report.py --benchmark benchmark-v2 --metrics results/imlo_pilot_metrics.csv --output results/imlo-pilot
python tools/render_pilot_examples.py --benchmark benchmark-v2 --output results/imlo-pilot/model_examples.png
python tools/package_imlo.py --output deliverables/IMLO_OrderGuard_development.zip
```

확대 데이터는 기존 폴더를 덮어쓰지 않고 생성합니다.

```powershell
python tools/generate_benchmark.py --output benchmark-expanded --variants 12 --include-controls
python tools/validate_benchmark.py --benchmark benchmark-expanded
```

위 확대 설정은 576개 정답 영상으로 구성됩니다. 실제 서로 다른 입력 수는 해시로 확인합니다. 두 가지 정답 / 여러 사건 간격이 같은 입력을 공유하므로 576을 독립 표본 수로 쓰면 안 됩니다. 출력 검토 후 수정한 설계는 개발 자료로 간주하고 최종 검증 자료를 새로 고정해야 합니다.

## 분석 기준

시간축 오류 수정: ncnn 폴더 모드의 시간식은 입력 수를 출력 수로 나눈 간격을 사용합니다. 입력 2장에 출력 33장을 요청한 기존 방식은 후반부를 마지막 프레임으로 채웠습니다. 수정한 runner는 64장을 요청하고 앞 33장만 보존해 정확히 0부터 1까지 1/32 간격을 구성합니다. 이 변경 이전의 RIFE / IFRNet 결과는 비교용으로 사용하지 않으며, 원본 파일은 각 장면 neural_work/legacy_outputs에 보존합니다. 프레임 수가 같다는 것만으로 시간축이 맞는 것은 아닙니다.

시간식 확인 출처:
- https://github.com/nihui/rife-ncnn-vulkan/blob/master/src/main.cpp
- https://github.com/nihui/ifrnet-ncnn-vulkan/blob/master/src/main.cpp

- 입력 두 장의 실제 SHA256을 확인하고 동일 입력을 같은 집단으로 묶습니다.
- 같은 입력의 모든 정답은 같은 개발 / 검증 분할에 배치합니다. 현재 예비시험 전체를 본 뒤 만든 분할은 사전등록된 홀드아웃 검증이 아닙니다.
- 서로 다른 모델 출력에 대해 프레임 수 / 프레임률 / 해상도를 확인합니다.
- 단일 기술 1차 지표는 모호 입력 집단별 절대 출력 사건 간격의 평균입니다. 동일 입력의 여러 정답을 독립 반복으로 세지 않습니다.
- 12.5 ms는 출력 1프레임의 해상도 기준일 뿐, 인간이 차이를 지각하는 임계값이 아닙니다. 0 / 6.25 / 12.5 / 25 ms 민감도를 함께 보고합니다.
- 검출 실패는 누락으로 보고하고 정답 / 0점으로 바꾸지 않습니다.
- FFmpeg PSNR / SSIM을 함께 계산합니다. 정적 배경 때문에 화질 수치가 높을 수 있으므로 수치 하나로 유효성을 주장하지 않습니다.
- 검출기가 흐려진 물체 / 두 겹 잔상에서도 올바른 통과시간을 산출하는지 수동 독립 주석 검증이 추가로 필요합니다. 색 분할 검출 성공률만으로 측정 타당성을 입증할 수 없습니다.
- RIFE v4.6 / IFRNet GoPro / CAIN은 오래된 공개 변환 구현입니다. 최신 알고리즘 전체의 대표라고 쓰지 않습니다. CAIN의 재귀 추론과 다른 모델의 직접 추론은 함께 달라지므로 구조 자체의 우열을 결론내리지 않습니다.

## 성공 / 중단 기준

1. 정답 영상에서 각 물체 통과시간 오차가 1프레임 미만인지 검사합니다.
2. 알고리즘별 검출 가능 비율 95% 관문을 확인합니다. 실패하면 해당 알고리즘 수치를 성공한 것처럼 비교하지 않고 실패 원인을 분석합니다.
3. 출력의 비영 순서가 항상 검출기 잡음 수준에 머무르거나, 등속 대조군과 구분되지 않거나, 독립 주석과 불일치하면 지표의 유용성이 입증되지 않은 것으로 보고합니다.
4. 외부 실사 검증 전에는 스포츠 판정 / 사고 책임 판단에 사용할 수 있다고 주장하지 않습니다.
5. 인간 오판과의 관계는 사전승인 후 별도 실험에서 검증해야 합니다.

## 제출 전 남은 작업

- 확대 자료를 고정하고 세 모델의 실제 출력을 생성합니다. 미리 본 자료와 최종 검증 자료를 구분합니다.
- 잔상 / 변형 / 가림 조건에서 통과시간 검출을 독립 주석으로 검증합니다.
- 가능하면 같은 재귀 일정으로 모델을 비교해 추론 방식의 영향을 확인합니다.
- BiM-VFI 등 비선형 운동 연구와 VFI 지각 품질 지표를 본문 수준에서 비교합니다. 시간 순서라는 결과변수만 바꾼 것이 충분한 기여인지 다시 판단해야 합니다. 세계 최초 / 신규성 확정 상태가 아닙니다.
- 재생시간 / 감지 정확도 / 실행 비용을 정리하고 실제 활용 범위를 제한합니다.
- 작성자가 실험과 코드를 설명할 수 있도록 기록을 검토하고 최종 영문 논문을 직접 작성합니다.

## 연구 질문 재구성 (2026-11-02)

이전 실험에서 보간에 의한 순서 반전을 확보하지 못했습니다(입력 17장 조건 0/24). 그래서 질문을 "보간 영상의 사건 순서를 믿어도 되는 조건은 무엇이고, 원본 입력 프레임만으로 그 조건을 자동 판별할 수 있는가"로 바꿨습니다. 계획 / 고정 해시 / 결과는 `trust-study/`에 있고, 재현 명령은 README의 신뢰 조건 연구 절에 있습니다.

IMLO 채점 기준(2026-11-02 확인: 연구 과정 35 / 실제 활용 가능성 30 / 기술적 타당성 25 / 글 10)과의 연결:

- 연구 과정: 반전 가설이 지지되지 않은 과정과 질문을 바꾼 이유를 그대로 씁니다.
- 실제 활용 가능성: 원본 영상만 검사하는 `tools/check_order_trust.py`의 실행 비용 / 실패 조건 / 사용자를 씁니다. 실제 영상에는 물체 추적기가 필요하다는 한계를 함께 씁니다.
- 기술적 타당성: 홀드아웃 고정 / 장면 단위 신뢰구간 / 측정 불가 보고 / 개발 자료 이후 설계 변경 기록.

홀드아웃 결과(2026-11-02 실행, 120장면): P1 원본 1단계 인증 클립 오답 RIFE 0/156, IFRNet 0/155. P2 미인증 클립 오답 비율이 스트레스 계열(5.8% / 4.5%)에서 등속(0%)보다 높음. P3 출력에서 1프레임 이상 벌어져 보이는 클립을 믿는 규칙은 모델마다 오답 2개를 믿음. 자세한 내용은 `trust-study/연구결과_요약.md`에 있습니다.

실제 영상 확인(2026-11-02~03, Wikimedia Commons의 CC BY-SA 3.0 뉴턴의 요람 슬로모션, Claude Code가 영상 검색 / 다운로드 / 측정 / 실행 지원): 원본 인증 사례 오답 RIFE 0/174, IFRNet 0/182. 미인증 사례에서 "결과가 원인보다 먼저" 보인 출력 RIFE 10/91, IFRNet 10/85. 영상 출처 표기(작성자 Nigos, CC BY-SA 3.0)는 보고서 그림과 참고문헌에 반드시 넣어야 합니다.

일반 속도 실제 영상 확인(2026-11-03, Wikimedia Commons "Carom billiards", 작성자 billclub, CC BY 3.0, 사전 고정; Claude Code가 영상 검색 / 다운로드 / 공 추적기 / 실행 / 분석 지원): 30 fps 원본을 정답으로 쓰고 15 / 7.5 / 5 fps로 솎아 보간했습니다. 원본 인증 사례 오답 RIFE 0/2114, IFRNet 0/1463. 미인증 사례에서 순서가 뒤집혀 보인 출력은 사후 추적 점검 후 RIFE 17개, IFRNet 16개이고, 그중 "맞은 공이 맞기 전에 움직이는" 장면이 4개 / 3개입니다. 개발 중 공 추적기가 선수의 옷을 공으로 읽어 원본 판별이 반대 순서를 인증한 사례가 1개 있었고, 모델 실행 전에 고쳐 기록했습니다. 영상 출처 표기(작성자 billclub, CC BY 3.0)는 보고서 그림과 참고문헌에 반드시 넣어야 합니다.

2026-11-11부터 Claude Code의 모델이 Claude Fable 5.2(Anthropic)로 바뀌었습니다. 아래 "프레임률 규칙 확인"과 "다른 계열 모델 확장"은 이 모델이 지원했습니다.

최종 점검과 탐색(2026-11-20, Claude Code(Claude Fable 5.2)가 지원): 테스트 / 고정 파일 / 대회 규정을 다시 확인했고, 제출 zip에 빠진 파일을 넣었으며, 코드 안내용 영어 문서 `README_EN.md`를 작성했습니다(보고서가 아니라 코드 설명). 앞뒤 네 장에서 사건 시각을 추정하는 순서 인식 방식의 사후 탐색(`tools/probe_order_aware.py`)도 했습니다. 당구의 미인증 사례에서 직선 방식의 순서 오답 40개가 23개로 줄었습니다. 프레임을 그리지 않은 궤적 수준 탐색입니다.

순서 인식 재시간 보간 시제품(2026-11-20, 사전 고정): "보간 신경망 자체가 앞뒤 관계를 처리하게 하면 어떨까"는 학생의 제안입니다. 새 신경망 학습은 이 노트북에서 할 수 없어, RIFE 출력에 덧붙이는 재시간 처리라는 형태와 설계 / 코드 / 실행 / 분석은 Claude Code(Claude Fable 5.2)가 지원했습니다. 작성한 파일은 `tools/run_order_aware.py` / `tests/test_order_aware.py` / `tools/describe_order_aware.py`(사후 분석) / `tools/plot_order_aware.py`(그림)와 `trust-study/order-aware/`의 계획 / 결과 기록입니다. 결과: 다시 그린 공의 위치 오차 중앙값이 당구에서 2.7 px → 1.2 px로 줄었고, 원본 인증 사례의 오답은 0개로 유지됐습니다(당구 0 / 2167, 외부 0 / 732). 당구 미인증 사례에서는 9개를 고치고 2개를 새로 틀렸지만 고친 사례는 서로 다른 장면 3개에서 나왔고, 오답은 0이 되지 않았습니다(11 / 1801). 같은 영상의 탐색을 본 뒤 만든 방법이라 처음 보는 자료에서의 시험은 아닙니다. 그림의 프레임 출처는 billclub, CC BY 3.0입니다. 학생이 이 결과를 보고서에 넣기로 정한 뒤(2026-11-20), Claude Code가 논문 너비에 맞춘 그림(`trust-study/order-aware/fig_order_aware_paper.png`)을 같은 코드로 만들고 보고서 계획의 구성 안내를 갱신했습니다. 보고서 문장과 그림 캡션은 학생이 직접 씁니다. 같은 날 화질 지도와 판별기 지도의 논문용 판(`tools/plot_paper_figures.py`: `trust-study/quality/fig_quality_map_paper.png`, `trust-study/verifier/fig_verifier_map_paper.png`, 두 그림을 합친 `trust-study/verifier/fig_quality_verifier_paper.png`)도 Claude Code가 만들었습니다. 숫자는 기존 결과 파일에서 그대로 읽었고 새 실험은 없습니다. 그림 아래의 칸 설명 줄은 코드가 넣은 영어 표기입니다.

2026-11-21: `deliverables/OrderGuard_English_Reference_Report.docx`와 같은 내용의 `deliverables/1차 초안.docx`는 문서 속성과 부제에 OpenAI Codex가 작성한 참고 보고서("AI-authored reference report")로 표시돼 있습니다. IMLO는 AI가 쓴 보고서를 받지 않으므로 이 문서는 제출물이 될 수 없고, 문장을 고쳐 쓰는 방식으로도 쓸 수 없습니다. 같은 날 Claude Code(Claude Fable 5.2)가 그 문서의 작은 그림들을 다중 패널 그림 5장으로 다시 그렸습니다(`tools/plot_report_figures.py`: 개념, 합성 홀드아웃, 실제 영상 세 편, 재시간 결과, 안전장치). 숫자는 기존 결과 파일에서 그대로 읽었고 새 실험은 없습니다. Claude Code는 그 문서의 숫자를 기록과 대조하고 문제점을 지적했으며, 문장은 쓰거나 고치지 않았습니다. 이어서 그림 전체를 검토해 보고서에 쓸 그림을 네 장으로 줄였고(`trust-study/report-figures/`, `tools/make_final_figures.py`와 `tools/plot_order_aware.py --paper`), 용어(kept frame / separating frame / reversed order / re-timing)와 색을 하나로 맞추고 그림 안의 설명 문장을 뺐습니다. 네 장 모두 AI가 짠 코드로 그린 그림이고, 캡션은 학생이 직접 씁니다. 같은 날 학생의 요청으로 활용 절에 넣을 판정 흐름 도식(`trust-study/report-figures/fig5_decision_flow.png`, 같은 스크립트의 `decision_flow`)을 Claude Code가 추가로 그렸습니다. 도식 안의 두 숫자(색 추적기 프레임당 3~24 ms, 사람 확인 한 장 0.99초)는 기존 결과 파일에서 읽었습니다. 이 도식은 따로 시험한 부품을 이어 붙인 제안 절차이며, 전체를 한 번에 돌려 본 실험은 없습니다.

합성 홀드아웃에서 CAIN(2026-11-22, 사전 고정): 표의 빈칸(합성 홀드아웃 x CAIN)을 시험해야 하지 않느냐는 학생의 지적으로 추가했습니다. Claude Code(Claude Fable 5.2)가 도구(`tools/run_holdout_cain.py`, `tests/test_holdout_cain.py`)와 계획서(`trust-study/models-holdout/PROTOCOL.md`)를 만들고 실행과 집계를 했습니다. 홀드아웃의 고정된 장면 코드에 CAIN만 바꿔 끼웠습니다. 결과: 가르는 프레임이 있는 읽을 수 있는 출력 156개 중 뒤집힘 0개(주 기준 통과), 없는 출력 204개 중 뒤집힘 5개(모두 30 fps 스트레스 계열), 읽을 수 없는 출력 0개. CAIN은 홀드아웃을 처음 고정할 때의 계획에 없던 모델이라는 점을 보고서에 밝혀야 합니다.

활용 가능성 보강(2026-11-22): 활용 가능성 평가가 낮게 나온다는 학생의 지적으로 시작했습니다. Claude Code(Claude Fable 5.2)가 한 일은 두 가지입니다. (1) AI 보간이 실제로 쓰이는 사례(EVS XtraMotion, 삼성 Instant Slow-mo, Flowframes)를 검색해 `trust-study/관련연구.md`에 인용 후보로 정리했습니다. 학생이 직접 읽고 확인해야 인용할 수 있습니다. (2) 연구의 부품들을 사용자용 도구 하나로 묶고(`tools/orderguard_check.py`, `tests/test_orderguard_check.py`), 정답 없이 실행한 결과를 30 fps 원본으로 채점하는 시험(`tools/run_tool_end_to_end.py`, `trust-study/tool-end-to-end/`, 사전 고정)을 설계하고 실행했습니다. 결과: 기본 설정의 도구가 말한 순서 7,313개 중 뒤집힘 0개, 없는 사건 0개(사후 집계로 서로 다른 사건 쌍은 당구 794개, 외부 254개). 판정 흐름 도식의 시간 표기도 이 시험의 측정값으로 바꿨습니다. 같은 두 영상을 쓴 시험이라 처음 보는 영상에서의 검증은 아닙니다.

외부 검토 의견 반영(2026-11-22): 학생이 받은 검토 의견(도구 판정을 독립적인 정답과 대조할 것, 전체 처리 시간을 잴 것)에 따라 Claude Code(Claude Fable 5.2)가 두 가지를 했습니다. (1) 명령 시작부터 보고서 페이지 생성까지의 전체 시간을 쟀습니다(`tools/time_orderguard_check.py`, 사후 측정): 당구 한 촬영 구간(21.6초)이 7.5 fps에서 14.0초, 15 fps에서 23.7초, 외부 영상(8.2초)이 7.5 fps에서 11.0초. (2) 사람이 원본 30 fps 프레임에서 순서를 직접 읽어 도구 판정과 대조하는 판독 자료를 만들었습니다(`tools/make_human_truth.py`, `tools/score_human_truth.py`, `tests/test_human_truth.py`, `trust-study/human-truth/`, 판독 전 고정). 문항 60개는 고정된 씨앗으로 뽑았고, 화면에는 추적기 표시와 도구 판정이 없습니다. **판독은 학생이 직접 합니다.** AI는 판독하지 않았고, 페이지가 동작하는지만 기계적으로 만든 답으로 확인했습니다.

사람 판독 채점과 사후 확인(2026-11-22): 학생이 60문항을 직접 판독했고(약 8분), Claude Code(Claude Fable 5.2)가 고정된 채점 도구로 채점했습니다. 미리 정한 기준 H1은 실패했습니다(도구가 순서를 말했고 사람이 확정한 45문항 중 반대 3개, 없는 사건 0개). 계획서에 적은 대로 Claude Code가 반대였던 문항의 원본 프레임을 확대해 확인했습니다(`tools/describe_human_truth.py`, `trust-study/human-truth/post_hoc.json`, `사후확인.md`). 판독 프레임 120개 중 103개가 공의 가장자리가 선에 닿는 시점과 맞았고, 반대였던 3문항 중 2문항은 두 사건의 답이 서로 바뀌어 있었으며 1문항은 가장자리 기준과 중심 기준의 순서가 달랐습니다. 이 확인은 결과를 본 뒤에, 도구를 만든 AI가 한 것이므로 독립된 검증이 아닙니다. 판정과 처음 판독 값은 바꾸지 않았습니다.

원리와 실패 사례를 잇는 사후 분석(2026-11-22): 학생이 다른 AI에게서 받은 검토 의견(같은 원본 프레임에 두 순서가 가능함을 보일 것, 역전 12건이 입력 5개에 몰려 있음을 표로 넣을 것, 시간창 식과 연결할 것)을 Claude Code(Claude Fable 5.2)가 고정 기록과 대조했습니다(`tools/describe_order_ambiguity.py`, `trust-study/order-ambiguity/`, 신경망 재실행 없음). 제안의 숫자는 기록과 맞았습니다. 추가로 Claude Code가 (1) 네 자료와 세 모델의 뒤집힌 출력 111개가 모두 두 사건 사이에 남긴 프레임이 없는 경우였다는 것, (2) 합성 입력 125개에서 남긴 프레임이 픽셀까지 같고 순서가 반대인 움직임을 만들 수 있다는 것(125 / 125, 속력이 장면 생성기 범위 안인 것은 70개)을 계산했습니다. 이 분석의 방향은 다른 AI의 제안에서, 계산과 확장은 Claude Code에서 나왔습니다. 같은 날 학생의 요청으로 Claude Code가 그림 1의 (c)를 도식에서 장면 5067의 실제 기록으로 바꿔 그렸습니다(`tools/make_final_figures.py`의 `reversed_scene`, `scene_panel`). 이전 판은 `fig1_concept_schematic.png`로 남겼습니다.

속력 한계와 위치 오차(2026-11-22): 학생이 다른 AI에게서 받은 두 번째 제안의 계산(속력을 100~1500 px/s로 제한했을 때 한 순서만 가능한 입력이 125개 중 8개, 위치 오차 ±0.5 px에서 3개, ±1 px에서 0개)을 Claude Code(Claude Fable 5.2)가 따로 계산해 같은 값을 얻었습니다(`tools/describe_order_ambiguity.py`의 `speed_limit`). 이 계산으로 Claude Code가 앞서 적은 '속력이 범위 안인 반대 순서 움직임 70개'가 적게 센 값이라는 것이 드러나 기록을 정정했습니다.

두 번째 추적기로 다시 채점(2026-11-22): 학생이 다른 AI에게서 받은 제안(기존 영상에서 다른 추적 방식으로 다시 채점할 것)에 따라 Claude Code(Claude Fable 5.2)가 공의 윤곽으로 위치를 재는 두 번째 추적기를 만들었습니다(`tools/shape_tracker.py`, `tools/run_second_tracker.py`, `tests/test_second_tracker.py`, `trust-study/second-tracker/`). 평가에 쓰지 않는 당구 첫 촬영 구간에서만 맞추고, 계획과 코드를 고정한 뒤 평가 영상에 돌렸습니다. 외부 영상에서는 도구가 말한 순서 1928개 중 1906개가 확인되고 반대가 0개여서 미리 정한 기준을 통과했습니다. 당구 영상에서는 두 번째 추적기가 촬영 구간 세 개에서 공 이름을 정하지 못해 판정하지 않았습니다. 원인(빨간 공이 쿠션에 붙어 있으면 색 무리가 만들어지지 않는 규칙)은 Claude Code가 고정 직전에 넣은 규칙이었습니다. 사후 분석으로 그 규칙을 풀어 다시 보니 당구 영상의 5385개 중 5257개가 확인되고 반대는 0개였습니다(`tools/describe_second_tracker.py`). 이 과정에서 색 추적기의 중심이 공마다 2~3 px, 무늬가 있는 공에서는 8.8 px 치우친다는 것이 드러났습니다.

보간 출력을 채택하는 방식과의 비교(2026-11-23): 학생이 다른 AI에게서 받은 제안(외부 영상에서 RIFE 출력을 채택하는 방식과 가르는 프레임 규칙의 판정 수와 처리 시간을 비교할 것)에 따라 Claude Code(Claude Fable 5.2)가 고정 기록에서 두 규칙의 판정 수를 다시 세고 처리 시간을 쟀습니다(`tools/compare_adoption_rules.py`, `trust-study/adoption-compare/`). 제안에 적힌 표(출력 규칙 307 / 0 / 41, 가르는 프레임 규칙 223 / 0 / 125)는 그대로 재현되었습니다. Claude Code가 같은 규칙을 기록의 다른 조건에도 적용해, 실제 영상에서 출력 규칙이 반대 순서를 채택한 경우가 모두 17개 있다는 것을 함께 적었습니다(제안은 외부 영상의 한 조건만 표에 올리자고 했습니다). 처리 시간은 가르는 프레임 규칙 10.6초, 출력 규칙 76.9초였습니다.

제출용 코드 정리(2026-11-24): 팀원의 요청으로 Claude Code(Claude Fable 5.2)가 `/simplify` 절차(재사용, 단순화, 효율, 구조를 보는 검토 에이전트 네 개)로 제출용 파이썬 코드를 검토하고 정리했습니다. 해시가 고정된 44개 파일(trust-study의 고정 기록 36개, 초기 실험의 고정 기록 7개, 판독 페이지 틀 1개)은 고치지 않았습니다. 한 일: (1) 11월 21일의 폴더 정리로 `IMLO 관련/tools/`에 가 있던 `build_imlo_report.py`와 `package_imlo.py`를 `tools/`로 되돌려, import가 깨져 있던 도구 13개와 테스트 모듈 5개를 다시 동작하게 함. (2) 패키징 도구가 폴더 정리 뒤의 위치에서 문서와 그림을 찾도록 고치고, 이름이 적힌 파일이 없으면 멈추게 함. (3) 여러 도구가 공통으로 쓰는 것을 `tools/project_files.py` 하나로 모음(보고서 폴더 위치, .jsonl 기록 읽기, 영상이나 모델 파일이 없을 때의 안내). (4) 고정되지 않은 도구 16개에서 중복 코드, 쓰이지 않는 인자와 상수, 같은 파일을 여러 번 읽는 부분을 줄임. 결과 숫자를 바꾸는 수정은 하지 않았습니다. 정리 전의 코드는 `_backup/code_before_simplify_2026-11-24.zip`에 있고, 정리 전후에 도구들이 쓰는 결과 파일과 그림 26개가 바이트 단위로 같다는 것을 다시 실행해 확인했습니다.

다른 계열 모델 확장(2026-11-11, 사전 고정, 수정 1회; Claude Code가 설계 / 코드 / 실행 / 분석 지원): 광학 흐름을 쓰지 않는 CAIN(nihui의 cain-ncnn-vulkan 20220728)을 요람 / 당구 / 외부 영상에 같은 기준으로 실행했습니다. 인증 사례 1707개에서 출력 오답은 0개였고, 미인증 사례에서는 순서가 뒤집혀 보인 출력이 요람 26개, 당구 4개, 외부 영상 0개였습니다. 첫 실행은 실행 파일 결함(64의 배수가 아닌 프레임 크기에서 검은 프레임)으로 무효 처리했고, 도구를 고쳐 다시 실행했습니다. 수정 과정은 `trust-study/models/PROTOCOL.md`에 있습니다. DAIN은 이 노트북에서 실행되지 않아 제외했습니다.

프레임률 규칙 확인(2026-11-11, 사후 분석; Claude Code가 코드 / 분석 지원): 당구 실험의 고정 기록으로 프레임률 표의 식(L = G − m / v1 − m / v2 > T이면 항상 인증)을 대조했습니다. "항상 인증"으로 예측된 1880개 사례 중 미인증은 30개였고, 그중 29개는 남긴 프레임에서 공을 찾지 못한 경우였습니다. "인증 불가"로 예측된 84개 중 인증은 0개였습니다. 자세한 내용은 `trust-study/fps-rule/`에 있습니다.

근거 프레임 판독(2026-11-11, 사전 고정): 판독 그림, 페이지, 채점 코드는 Claude Code가 만들었고, **판독은 학생이 정답을 모른 채 직접 수행**했습니다. 틀린 인증 20개 중 판독 후 남은 것은 1개(17개 잡음, 2개 모르겠음), 맞은 인증 중 잃은 것은 0개, 한 장 판단 시간은 중앙값 0.99초로 사전 기준을 통과했습니다.

외부 영상 확인(2026-11-10~11, 사전 고정; Claude Code가 영상 검색 / 다운로드 / 코드 / 실행 / 분석 지원): Wikimedia Commons "(ENG) 당구 여신 차유람 당황시킨 대환장 당구 내기... (운동뭐하니-) Ep.05"(작성자 힙으뜸, CC BY 3.0)의 천장 카메라 리플레이(8.2초)에서 아무것도 조정하지 않고 다시 시험했습니다. 원본 인증 사례의 순서 오답은 RIFE 0/696, IFRNet 0/695였고, 미인증 사례에서는 순서가 뒤집혀 보인 출력이 RIFE 1개, IFRNet 11개였습니다. 판별기 + 빈 프레임 없음의 반대 인증은 25조건 모두 0건이었지만, 고정 추적기도 0건이어서 판별기의 효과는 이 영상으로 확인되지 않았습니다. 영상 출처 표기(작성자 힙으뜸, CC BY 3.0)는 보고서에 쓰면 반드시 넣어야 합니다.

학습 기반 공 판별기(2026-11-10, 사전 고정; Claude Code가 설계 / 코드 / 학습 / 실행 / 분석 지원): 후보 덩어리가 진짜 공인지 판단하는 그래디언트 부스팅 분류기를 정답 추적에서 자동으로 얻은 라벨로 학습하고, 촬영 구간 하나를 빼고 학습한 뒤 뺀 구간에서 화질 실험 24조건과 원래 프레임을 시험했습니다. 판별기만으로는 반대 인증 43건(사전 주 기준 실패)이었고, "빈 프레임 없음" 규칙을 더하면 25조건 전체 0건(인증 32,765건)이었습니다. 자세한 내용은 `trust-study/verifier/`에 있습니다.

원본 화질 실험(2026-11-09, 사전 고정, 보간 없음; Claude Code가 설계 / 코드 / 실행 / 분석 지원): 당구 영상의 남긴 프레임만 해상도 / 압축 / 노출을 바꿔 나쁘게 만들자, 원본만 보는 판별이 반대 순서를 인증한 사례가 생겼습니다(조건별 5100개 중 0~133개). 사후 분석에서 원인은 모두 추적 오류였고(분류 불가 일부 포함), "빈 프레임 없음" 규칙이 대부분을 막았지만 전부는 아니었습니다. 자세한 내용은 `trust-study/quality/`에 있습니다.

2026-11-03 Claude Code가 관련 연구 검색과 서지 확인을 지원했고 결과를 `trust-study/관련연구.md`(조사 메모, MLA 9판 후보 목록)에 정리했습니다. 보고서에 인용할 논문은 학생이 직접 읽고 서지 정보를 다시 확인해야 합니다.

## IMLO 공식 규정 확인

2026-11-02 확인: 영문 PDF / 참고문헌 제외 10쪽 이내 / MLA 9판 / Times New Roman 12pt / 두 줄 간격 / 1인치 여백 / Python 코드 ZIP 150 MB 이내입니다. AI 사용 내역은 공개해야 하며 AI가 작성한 보고서는 금지됩니다. 이 개발 기록과 자동 기술 보고서를 최종 논문으로 그대로 제출하면 안 됩니다.

- https://imlo.org/format
- https://imlo.org/ai-policy

## AI 지원 내역

Codex가 기존 코드 검토, 코드 작성 / 수정, 로컬 모델 실행, 자동 집계 및 개발 기록 작성을 지원했습니다. 사람 대상 자료를 생성하거나 인간 검증 결과를 가정하지 않았습니다. 최종 논문의 판단과 결론은 학생 작성자가 직접 검토하고 자신의 문장으로 작성해야 합니다.

2026-11-02부터 Claude Code(Anthropic, Claude Opus 5.5)가 `trust-study/`의 신뢰 조건 연구를 지원했습니다. 연구 질문 재구성 제안, 연구 계획 초안, `src/trust_guard.py` / `tools/run_trust_study.py` / `tools/analyze_trust_study.py` / `tools/build_trust_report.py` / `tools/plot_trust_figures.py` / `tools/describe_trust_errors.py` / `tools/plot_trust_mechanism.py` / `tools/run_real_cradle.py` / `tools/analyze_real_cradle.py` / `tools/plot_real_cradle.py` / `tests/test_real_cradle.py` / `tools/run_real_carom.py` / `tools/analyze_real_carom.py` / `tools/check_carom_tracking.py` / `tools/plot_real_carom.py` / `tests/test_real_carom.py` / `tools/run_carom_quality.py` / `tools/describe_quality_errors.py` / `tools/plot_carom_quality.py` / `tests/test_carom_quality.py` / `tools/run_verifier_study.py` / `tools/plot_verifier_study.py` / `tests/test_verifier_study.py` / `tools/run_external_check.py` / `tests/test_external_check.py` / `tools/check_fps_rule.py` / `tests/test_fps_rule.py` / `tools/run_model_extension.py` / `tests/test_model_extension.py` / `tools/describe_model_frames.py` / `tools/probe_order_aware.py` / `README_EN.md` / `tools/make_number_table.py` / `tools/make_evidence_review.py` / `tools/evidence_review_template.html` / `tools/score_evidence_review.py` / `tests/test_evidence_review.py`(판독 그림 / 페이지 / 채점 도구; 판독 자체는 학생이 직접 수행) / `tools/check_order_trust.py` / `tools/render_trust_example.py` / `tests/test_trust_guard.py` 작성, 로컬 모델 실행, 자동 집계, 결과 기록 초안(`trust-study/연구결과_요약.md`) 작성이 포함됩니다. 이 기록은 제출 논문이 아니며, IMLO 규정상 최종 보고서는 학생이 직접 써야 합니다.

## 모델 구현 출처

- RIFE ncnn-Vulkan: https://github.com/nihui/rife-ncnn-vulkan
- RIFE 원 연구 구현: https://github.com/hzwer/ECCV2022-RIFE
- IFRNet ncnn-Vulkan: https://github.com/nihui/ifrnet-ncnn-vulkan
- CAIN ncnn-Vulkan: https://github.com/nihui/cain-ncnn-vulkan

이 배포판은 모델 원 저자의 PyTorch 구현과 동일 환경이 아닙니다. 모델 가중치와 외부 실행파일은 제출 준비 ZIP에 포함하지 않습니다.
