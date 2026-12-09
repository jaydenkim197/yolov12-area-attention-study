# YOLOv12-N Adaptive Area Attention 실험

P4의 영역 수를 `L=2·4·8`로 고정한 조건과 이미지마다 영역 수를 고르는 학습형 Selector를 비교한다. 모든 조건에서 저자의 YOLOv12-N turbo 체크포인트를 사용하며 P5는 `L=1`로 고정한다. 검출기 가중치를 고정하고 Selector만 학습한다.

명령은 Linux Bash 기준이다. `$STUDY_ROOT`, `$RUN_ROOT`, `$PY`, `$AUTHOR_REPO`, `$WEIGHTS`, `$COCO_PREP`, `$DEVICE`, `$COCO_ANNOTATIONS`는 공통 설치 단계의 절대 경로 및 GPU 설정을 사용한다. 각 `--out`에는 새 폴더나 빈 폴더를 지정한다. [Setup](../README.md#setup)

## 1. 고정 영역 수 비교

COCO val2017 전체 5,000장을 평가한다. G4는 기준군이다. 스크립트는 먼저 20장에서 G4의 검출 상자가 원본 모델과 일치하는지 검사한 뒤, 실험군별 AP와 예측 JSON을 저장한다. 빠른 확인에는 `coco100.yaml`과 별도 출력 폴더를 사용한다.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

"$PY" "$STUDY_ROOT/adaptive/fixed_area_experiment.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --data "$COCO_PREP/coco2017.yaml" --out "$RUN_ROOT/adaptive/fixed-coco2017" \
  --areas 2 4 8 --device "$DEVICE" --imgsz 640 --seed 42 \
  --parity-images 20 --workers 2
```

## 2. 개발 데이터 Oracle

COCO train2017에서 seed 42로 개발용 500장과 학습용 2,000장을 추출한다. 두 목록과 val2017 평가용 5,000장은 서로 겹치지 않는다. Oracle만 실행한다면 `--selector-train-count 2000`을 생략할 수 있다. [실험 이미지 ID](results/image_ids/)

```bash
"$PY" "$STUDY_ROOT/adaptive/prepare_coco_validation.py" \
  --prepare-dev --annotations-zip "$COCO_ANNOTATIONS" \
  --output "$COCO_PREP" --seed 42 --workers 16 --selector-train-count 2000

"$PY" "$STUDY_ROOT/adaptive/area_oracle.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --manifest "$COCO_PREP/coco/dev/images.json" \
  --annotations "$COCO_PREP/coco/dev/instances_train2017.json" \
  --out "$RUN_ROOT/adaptive/oracle-dev500" --device "$DEVICE" --seed 42 \
  --timing-images 100 --warmup 30 --samples 100 --repeats 3 \
  --lambdas 0 0.25 0.5 1 2
```

각 이미지에서 P4의 `L=1·2·4·5·8·10·16·20`을 모두 실행해 원본 YOLOv12의 detection loss를 계산한다. Oracle은 정답 주석을 사용해 `정규화한 detection loss + λ × 정규화한 forward p50`을 최소화하는 경로를 고른다. 분모에는 각각 개발셋의 G4 평균 loss와 G4의 실측 p50을 쓴다. 비용 추정에는 각 고정 경로의 실측 p50과 선택 비율을 사용한다. 별도의 Selector 실행 시간은 이 추정 범위 밖이다. [Oracle 결과](results/oracle_dev_results.csv)

## 3. Selector 학습과 전체 평가

P4 입력의 128채널 feature map을 `AdaptiveAvgPool2d(2×2)`로 요약해 512차원 특징을 만든다. MLP `512→32→3`으로 `L=2·4·8` 가운데 하나를 선택한다. 학습 데이터에서 계산한 평균과 표준편차로 특징을 정규화한다. 학습셋의 G4 평균 loss와 비용표의 G4 p50을 분모로 정하고 세 후보 중 비용이 가장 낮은 경로를 학습 라벨로 사용한다. `λ=1`로 최대 20 epoch 학습하고 개발셋의 평균 경로 비용이 가장 낮은 체크포인트를 고른다. [개발셋 경로 분석](results/selector-dev-routing-diagnostics.json) · [학습 요약](results/selector_training_summary.json) · [학습 이력](results/selector_training_history.json)

`--area-costs`에 사용하는 공개 비용표는 RTX 3090에서 seed 42로 뽑은 val2017 이미지 100장의 고정 경로 forward p50이다. 다른 장비의 비용으로 학습하려면 아래 지연시간 측정 명령의 seed를 42로 지정하고, 출력 `summary.json`의 각 `arms[].p4_area`와 `arms[].timing.p50_ms`를 키와 값으로 갖는 JSON을 만든다. [학습에 사용한 비용표](results/selector_area_costs.json)

```bash
"$PY" "$STUDY_ROOT/adaptive/train_area_selector.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --train-manifest "$COCO_PREP/coco/selector_train/images.json" \
  --train-annotations "$COCO_PREP/coco/selector_train/instances_train2017.json" \
  --dev-manifest "$COCO_PREP/coco/dev/images.json" \
  --dev-annotations "$COCO_PREP/coco/dev/instances_train2017.json" \
  --area-costs "$STUDY_ROOT/adaptive/results/selector_area_costs.json" \
  --areas 2 4 8 --lambda 1 --device "$DEVICE" --seed 42 --epochs 20 \
  --out "$RUN_ROOT/adaptive/selector-train2000"

"$PY" "$STUDY_ROOT/adaptive/eval_area_selector.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --selector "$RUN_ROOT/adaptive/selector-train2000/selector.pt" \
  --data "$COCO_PREP/coco2017.yaml" --out "$RUN_ROOT/adaptive/selector-val2017" \
  --fixed-run "$RUN_ROOT/adaptive/fixed-coco2017" \
  --device "$DEVICE" --seed 0 --workers 2 \
  --benchmark --timing-images 100 --warmup 30 --samples 100 --repeats 3
```

평가 스크립트는 이미지마다 선택한 경로 하나만 실행됐는지 확인하고 `choices.json`에 선택을 저장한다. `--fixed-run`은 각 영역 수의 선택 횟수를 유지한 채 이미지별 선택을 다섯 번 섞어 AP를 계산한다. 빠른 데모에는 평가 명령의 데이터를 `coco100.yaml`로 바꾸고 `--fixed-run`과 `--benchmark`를 생략한다. 생성된 `demo/`의 파일명에서 선택한 `L`을 확인할 수 있다.

## 지연시간 측정

아래 고정 경로 측정은 학습형 평가와 같은 100장, GPU, 배치 1에서 수행한다. `summary.json`의 `timing_pool`과 `timing_settings`로 비교 조건을 대조한다. Forward는 입력 전송이 끝난 뒤부터 모델 출력까지, end-to-end는 메모리의 이미지부터 전처리·전송·추론·NMS를 거쳐 CPU가 검출 상자를 받을 때까지 측정한다. 보고한 메모리는 PyTorch CUDA의 최대 할당량이다.

학습형의 Forward에는 P4의 Pooling, MLP, `argmax().item()`과 선택된 L로 실행한 검출기 전체가 포함된다. 두 측정의 중앙값은 별도 반복에서 구했으므로 그 차이로 전처리나 NMS만의 시간을 구할 수 없다.

```bash
"$PY" "$STUDY_ROOT/adaptive/fixed_area_experiment.py" \
  --repo "$AUTHOR_REPO" --weights "$WEIGHTS" \
  --source "$COCO_PREP/coco/full/val2017.txt" --out "$RUN_ROOT/adaptive/fixed-matched-timing" \
  --areas 2 4 8 --device "$DEVICE" --imgsz 640 --seed 0 --parity-images 3 \
  --benchmark --timing-images 100 --warmup 30 --samples 100 --repeats 3
```

## Colab T4 결과

COCO val2017 5,000장의 공식 mAP50–95를 보고한다. 지연시간은 같은 Tesla T4에서 PyTorch 2.5.1+cu121, CUDA 12.1, FP32, 640×640, 배치 1로 측정했다. Forward와 End-to-end는 seed 0으로 고른 동일 100장에서 각각 세 번 반복했다. Selector 라벨 정책을 재현하기 위해 기존 RTX 3090에서 측정한 학습 비용표와 `λ=1`을 사용했다. [T4 실행 설정](results/t4_run_config.json) · [학습 비용표](results/selector_area_costs.json)

| P4 설정 | mAP50–95 (%) | Forward p50 (ms) | End-to-end p50 (ms) |
|---|---:|---:|---:|
| 고정 L=2 | 40.2221 | 14.178 | 28.376 |
| 고정 L=4 | 40.2810 | 14.215 | 27.673 |
| 고정 L=8 | 40.2126 | 15.125 | 26.611 |
| 학습형 Selector | 40.2471 | 14.371 | 24.965 |

Selector와 G4의 AP 차이는 −0.0338%p였다. Selector의 Forward p50은 0.156 ms 길었고, End-to-end p50은 2.707 ms(9.8%) 짧았다. `G4 → Selector → G4` 순서로 같은 COCO100 입력을 측정한 End-to-end p50은 각각 29.241, 25.185, 29.673 ms였다. [고정 경로 결과](results/fixed_area_results.csv) · [학습형 비교](results/learned_selector_results.csv) · [전후 교차 측정](results/paired_timing_crosscheck.json) · [고정 경로 독립 측정](results/fixed_isolated_timing.json)

Selector는 `L=2·4·8`을 각각 1,568장, 1,952장, 1,480장에서 선택했다. 선택 비율을 맞춘 Shuffle 5회의 평균 AP는 40.2431%였고 표준편차는 0.0410%p였다. [Shuffle 5회 결과](results/selector_shuffle_trials.json)

개발용 500장에서 고정 G4의 AP는 46.5071%였다. 8개 후보 Oracle의 AP는 `λ=0.25`에서 47.3424%, `λ=2`에서 46.6324%였다. 각 설정의 추정 Forward 비용은 14.3016 ms와 13.9222 ms였다. [Oracle 결과](results/oracle_dev_results.csv)

### P4 Attention 점수 개수

640×640 입력에서 P4 특징 맵은 40×40이고 토큰 수 `N=1,600`이다. `L`개 영역으로 균등하게 나누면 한 Attention head가 계산하는 토큰 쌍 점수의 개수는 `L × (N/L)² = N²/L`이다.

| P4 영역 수 | head당 점수 개수 | val2017 선택 횟수 |
|---|---:|---:|
| L=2 | 1,280,000 | 1,568 |
| L=4 | 640,000 | 1,952 |
| L=8 | 320,000 | 1,480 |

val2017 5,000장의 실제 선택 횟수로 가중 평균하면 `(1,568 × 1,280,000 + 1,952 × 640,000 + 1,480 × 320,000) / 5,000 = 745,984`이다. 고정 G4의 640,000개와 비교하면 `(745,984 − 640,000) / 640,000 × 100 = 16.56%` 증가했다. 이 비율은 P4 Attention 블록 하나에서 head 하나가 계산하는 이론적 점수 개수에 해당한다. 모델 전체의 FLOPs와 지연시간은 별도 지표다. [val2017 선택 횟수](results/learned_selector_results.csv)

## RTX 3090 결과

별도로 수행한 RTX 3090 평가도 같은 YOLOv12-N turbo 체크포인트와 COCO val2017 5,000장을 사용했다. 두 지연시간은 같은 GPU와 입력 100장에서 PyTorch 2.5.1+cu121 FP32, 640×640, 배치 1로 세 번 반복해 측정했다.

| P4 설정 | mAP50–95 (%) | Forward p50 (ms) | End-to-end p50 (ms) |
|---|---:|---:|---:|
| 고정 L=2 | 40.2129 | 9.234 | 15.498 |
| 고정 L=4 | 40.2877 | 9.196 | 16.780 |
| 고정 L=8 | 40.2055 | 9.261 | 15.452 |
| 학습형 Selector | 40.2840 | 9.749 | 15.801 |

RTX 3090에서 Selector는 `L=2·4·8`을 각각 1,737장, 1,771장, 1,492장에서 선택했다. 5,000장 기준 head당 점수 개수의 가중 평균은 766,848개이며, 고정 G4 대비 **19.82%** 증가했다. [동일 입력 비교표](results/rtx3090/matched_timing_comparison.csv) · [RTX 3090 전체 공개 결과](results/rtx3090/README.md)

원래 고정 경로 CSV의 지연시간에는 독립 측정(seed 42)을 사용했다. 위 표의 지연시간은 학습형 평가와 동일한 입력을 사용한 seed 0 측정이다. [고정 경로 CSV](results/rtx3090/fixed_area_results.csv) · [전후 교차 측정](results/rtx3090/paired_timing_crosscheck.json) · [두 장비의 공통 이미지 ID](results/image_ids/)

## 후속 검증

1. **GPU 프로파일링**. 같은 이미지에 각 `L`을 적용하고 실행 순서를 바꿔 반복 측정한다. 공통 백본, P4 Attention, Selector의 Pooling·MLP·`argmax().item()`, 전처리와 NMS를 나눠 기록한다. 구간별 실측값으로 영역 수가 전체 Forward와 end-to-end 지연에 미치는 영향을 확인한다.

2. **실측 비용을 반영한 학습 목적함수 개선**. 프로파일링에서 확인한 경로별 지연을 비용표에 반영해 detection loss와 함께 최적 경로를 다시 계산한다. 가중치 `λ`는 개발셋에서 비교하고, Selector 실행에 드는 비용은 학습형의 전체 지연 평가에 포함한다.

3. **Selector 재학습 및 독립 평가**. 하나의 YOLOv12-N 검출기 체크포인트를 모든 비교군에서 공유하고 가중치를 고정한 상태에서 Selector만 다시 학습한다. 학습·개발에 사용하지 않은 val2017에서 고정 G4 및 선택 비율을 맞춘 Shuffle과 AP를 비교하고, 같은 입력과 장비에서 Forward와 end-to-end 지연을 다시 측정한다.

위 프로파일링에서 기존 실험의 end-to-end 차이가 어느 구간에서 발생했는지 확인한다.

ChatGPT와 OpenAI Codex를 논문·코드 이해, 실험 설계 검토, 재현 코드 작성과 결과 정리에 활용했다.
