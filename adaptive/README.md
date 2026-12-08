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

P4 입력의 128채널 feature map을 `AdaptiveAvgPool2d(2×2)`로 요약해 512차원 특징을 만든다. MLP `512→32→3`으로 `L=2·4·8` 가운데 하나를 선택한다. 학습 데이터에서 계산한 평균과 표준편차로 특징을 정규화한다. 학습셋의 G4 평균 loss와 비용표의 G4 p50을 분모로 정하고 세 후보 중 비용이 가장 낮은 경로를 학습 라벨로 사용한다. `λ=1`로 최대 20 epoch 학습하고 개발셋의 평균 경로 비용이 가장 낮은 체크포인트를 고른다. [3개 후보 Oracle](results/selector_dev_oracle.json) · [학습 요약](results/selector_training_summary.json) · [학습 이력](results/selector_training_history.json)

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

## 결과

AP는 COCO val2017 전체 5,000장의 공식 mAP50–95다. 지연시간은 RTX 3090, PyTorch CUDA FP32, 640×640 입력에서 같은 100장을 세 번 반복해 측정했다.

| P4 설정 | mAP50–95 (%) | Forward p50 (ms) | End-to-end p50 (ms) |
|---|---:|---:|---:|
| 고정 L=2 | 40.2129 | 9.234 | 15.498 |
| 고정 L=4 | 40.2877 | 9.196 | 16.780 |
| 고정 L=8 | 40.2055 | 9.261 | 15.452 |
| 학습형 Selector | 40.2840 | 9.749 | 15.801 |

Selector는 `L=2·4·8`을 각각 1,737장, 1,771장, 1,492장에서 선택했다. 선택 비율을 맞춘 Shuffle 5회의 평균 AP는 40.2392%, 표준편차는 0.0270%p였다. Selector와 G4의 AP 차이는 −0.0037%p였고, Selector의 forward p50은 0.553 ms 길었다. End-to-end p50은 이 비교에서 0.979 ms 짧았다. 별도 전후 측정에서 고정 G4의 end-to-end p50은 16.95 ms와 15.52 ms로 변동했다. [고정 경로 결과](results/fixed_area_results.csv) · [학습형 비교](results/learned_selector_results.csv) · [동일 조건 전후 측정](results/paired_timing_crosscheck.json)

개발용 500장에서 `λ=2`인 8개 후보 Oracle의 AP는 47.2029%였고 같은 개발셋에서 고정 G4의 AP는 46.5086%였다. Oracle의 추정 forward 비용은 9.2866 ms였다. 학습형 Selector의 전체 val2017 결과는 위 표에 제시했다. [Oracle 결과](results/oracle_dev_results.csv)

### 후속 검증

이 실험에서 검출기는 하나의 checkpoint를 공유하고 Selector만 학습했다. 이 조건을 유지한 채 공통 백본, P4 Attention, 영역 선택 단계, 검출 후처리의 지연을 따로 측정하면 L에 따른 P4 연산량 차이가 전체 Forward에 얼마나 반영되는지 확인할 수 있다. 영역 선택은 `argmax().item()`에서 GPU 결과를 CPU 쪽으로 읽으므로 프로파일링 때 이 지점을 따로 기록할 수 있다.

같은 이미지에 각 L을 강제로 적용해 경로별 시간을 비교하고, 반복마다 실행 순서를 바꿔 End-to-end 변동을 확인하는 것이 다음 검증 과제다. 현재 결과에는 단계별 측정값이 없어 작은 L의 선택과 End-to-end 차이 사이의 인과관계는 확인할 수 없다.

ChatGPT와 OpenAI Codex를 논문·코드 이해, 실험 설계 검토, 재현 코드 작성과 결과 정리에 활용했다.
