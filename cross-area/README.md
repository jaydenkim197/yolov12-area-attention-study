# Cross-Area Attention

YOLOv12-N turbo의 P4에 다른 영역의 요약 정보를 더해 검출 성능을 비교했다. 각 Query는 자기 영역의 원본 K/V 400개와 이미지 전체의 대표 K/V를 참조한다. P4의 영역 수는 4, P5는 1로 유지한다. \(R\)은 영역당 대표 Token 수로, 각 Query가 참조하는 K/V 수는 \(400 + 4R\)이다.

AvgPool과 MaxPool은 projection을 거친 K와 V를 각각 요약한다. AttentionPool은 P4의 각 AAttn에서 64채널 K에 bias 없는 Linear scorer를 적용하고, 영역 내부 Softmax 가중치로 K와 V를 합산한다. Scorer 가중치 256개를 0으로 초기화해 평균과 같은 출력에서 시작한다. 학습 시 검출기 가중치와 BatchNorm 상태를 고정했다.

## 전체 COCO val2017 결과

공식 검증 이미지 5,000장, 640×640, batch 1, RTX 3090, PyTorch 2.5.1과 CUDA 12.1에서 평가했다. FP32를 사용하고 FlashAttention과 TF32를 비활성화했다. 검출은 저자 validator, 지표는 COCO bbox evaluator로 계산했다.

| 조건 | 영역당 대표 Token | mAP50–95 | G4 대비 |
| --- | ---: | ---: | ---: |
| G4 | 0 | 40.2809% | 기준 |
| R1 | 1 | 40.2865% | +0.0056%p |
| R2 | 2 | 40.2845% | +0.0035%p |
| R4 | 4 | 40.2799% | −0.0011%p |
| R8 | 8 | 40.2885% | +0.0076%p |
| R16 | 16 | 40.2756% | −0.0053%p |
| MaxPool | 1 | 29.3870% | −10.8940%p |
| AttentionPool | 1 | 40.2883% | +0.0074%p |

R8과 AttentionPool의 AP 차이는 G4 대비 0.01%p 이내였다. 경계 객체 18,596개에서 평균 Recall@0.50–0.95는 G4 72.3661%, AttentionPool 72.4032%였다. IoU 0.50에서는 AttentionPool이 G4보다 경계 객체 3개를 더 검출했고, 비경계 객체는 5개 적게 검출했다. [AP와 객체 크기별 지표](results/val2017-comparison.csv) · [경계 객체 Recall](results/val2017-boundary-recall.csv)

AttentionPool의 AvgPool(R1) 대비 AP 차이는 COCO100의 +0.0957%p에서 전체 val2017의 +0.0018%p로 줄었다. 두 세트에 모두 들어간 100장의 예측은 여덟 조건에서 각각 일치했다. 대표 Token을 여러 개 쓴 조건의 지연시간은 아래 COCO100 파일럿에서 비교했다.

## COCO100 파일럿 결과

| 비교 | 관찰 |
| --- | --- |
| AvgPool과 MaxPool | AvgPool의 mAP50–95는 G4 대비 −0.0012%p, MaxPool은 −14.0829%p였다. Forward p50은 각각 +3.026%, +3.080%였다. [측정값](results/coco100-pooling.csv) |
| SpatialAvgPool | 각 영역을 2×2로 구획해 \(R=4\)를 적용했다. 타 영역 Token에 대한 Attention 합계는 AvgPool의 0.1921%에서 0.8485%로 늘었고, AP는 0.0319%p 낮았다. [측정값](results/coco100-spatial.csv) |
| 대표 Token 개수 | R16의 AP는 52.5813%로 G4 대비 +0.0409%p였고, Forward p50은 10.4219 ms에서 10.8218 ms로 늘었다. [측정값](results/coco100-token-count.csv) · [경계 분석](results/coco100-boundary-recall.csv) |
| 학습한 AttentionPool | AvgPool 대비 AP는 +0.0957%p였고 AP Small은 −0.3194%p였다. Forward p50은 10.8553 ms에서 12.5677 ms로 늘었다. [측정값](results/coco100-attention-pooling.csv) |
| 동일 조건 Fine-tuning | 3 epoch 후 G4는 38.7327%, AvgPool은 42.2877%, MaxPool은 39.2476%, SpatialAvgPool은 41.9652%였다. AvgPool은 Fine-tuning한 G4보다 3.5550%p 높았고 자체 학습 전보다 10.2515%p 낮았다. [측정값](results/coco100-finetuned.csv) |

[대표 K/V 교차 실험 및 G4 BatchNorm 진단](results/diagnostics.md)에서 성능 변화의 원인을 별도로 점검했다. 표의 지연은 COCO100에서 측정한 값이다. 워밍업 30회 후 같은 100장을 3회 측정했다. Forward는 GPU 입력 준비 이후 모델 출력까지이며, End-to-end는 메모리에 로드된 이미지의 LetterBox부터 CPU 검출 결과까지다.

## 재현

[루트 준비 절차](../README.md)에서 Bash 변수와 COCO 데이터를 준비한다. 이 순서는 `$COCO_PREP/coco100.yaml`, `$COCO_PREP/coco2017.yaml`, `$COCO_PREP/coco/{dev,selector_train}`을 사용한다. AttentionPool 학습과 Fine-tuning에는 별도로 추출한 Dev 500장과 학습 2,000장이 필요하다. 스크립트가 검사하는 비교 조건에 맞춰 같은 RTX 3090 물리 인덱스와 가중치를 모든 단계에 쓰고, 각 단계는 해당 기기에서 생성한 요약 파일을 다음 단계에 넘긴다. 다른 곳에서 복사한 요약에는 원래 절대 경로와 기기 번호가 남아 있을 수 있다.

저자 코드 revision은 `64d5ffc6db35a1bde446689ab8450ecd43475e00`, `yolov12n-turbo.pt`의 SHA-256은 `37080c2891b94c62998f0bfb552dd70c32f9f2ee36618b9e7b3da49b49e150ac`이다. Python 환경에는 저자 YOLOv12의 의존성, Torch, NumPy, OpenCV, pycocotools가 필요하다.

### 1. 원본 동등성과 초기 Pooling 비교

대표 Token을 끈 코드와 원본 G4의 검출 헤드 출력을 20장에서 검사한다. 동등성 검사를 통과하면 같은 COCO100에서 G4, AvgPool, MaxPool을 측정한다.

~~~bash
set -euo pipefail
cross_src="$STUDY_ROOT/cross-area"
cross_runs="$RUN_ROOT/cross-area"
cross_args=(--repo "$AUTHOR_REPO" --helpers "$STUDY_ROOT/adaptive" --device "${DEVICE:-0}")
cross_val_json="$RUN_ROOT/data/coco/annotations/instances_val2017.json"
cross_val=(--weights "$WEIGHTS" --data "$COCO_PREP/coco100.yaml" --annotations "$cross_val_json")
mkdir -p "$cross_runs"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

"$PY" -B -u "$cross_src/run_cross_area.py" "${cross_args[@]}" "${cross_val[@]}" \
  --out "$cross_runs/pooling"
"$PY" -B "$cross_src/report_results.py" "$cross_runs/pooling/summary.json"
~~~

### 2. 공간 구획과 대표 Token 개수 비교

~~~bash
"$PY" -B -u "$cross_src/run_cross_area.py" "${cross_args[@]}" "${cross_val[@]}" \
  --experiment spatial --pilot-summary "$cross_runs/pooling/summary.json" \
  --out "$cross_runs/spatial"
"$PY" -B "$cross_src/spatial_report.py" "$cross_runs/spatial/summary.json"

"$PY" -B -u "$cross_src/evaluate_token_ablation.py" "${cross_args[@]}" \
  --pilot-summary "$cross_runs/spatial/summary.json" --out "$cross_runs/token-ablation"
~~~

### 3. AttentionPool 학습 및 검증

Scorer를 train2017 학습 2,000장으로 학습한다. 별도 개발 500장의 loss로 3 epoch 중 체크포인트를 선택한다.

~~~bash
train_split="$COCO_PREP/coco/selector_train"
dev_split="$COCO_PREP/coco/dev"
cross_train=(--weights "$WEIGHTS"
  --train-manifest "$train_split/images.json" --train-annotations "$train_split/instances_train2017.json"
  --dev-manifest "$dev_split/images.json" --dev-annotations "$dev_split/instances_train2017.json")

"$PY" -B -u "$cross_src/train_attention_pooling.py" "${cross_args[@]}" "${cross_train[@]}" \
  --pilot-summary "$cross_runs/spatial/summary.json" --out "$cross_runs/pool-training"
"$PY" -B -u "$cross_src/evaluate_attention_pooling.py" "${cross_args[@]}" \
  --pilot-summary "$cross_runs/spatial/summary.json" \
  --training-summary "$cross_runs/pool-training/summary.json" \
  --pool-state "$cross_runs/pool-training/pool_state.pt" --out "$cross_runs/pool-eval"

"$PY" -B -u "$cross_src/boundary_object_recall.py" \
  --summary "$cross_runs/token-ablation/summary.json" \
  --reference-summary "$cross_runs/pool-eval/summary.json" --out "$cross_runs/token-ablation/boundary"
~~~

### 4. 전체 검증 및 경계 객체 분석

모든 조건을 공식 val2017 5,000장에서 평가한다. 경계 객체는 640×640 LetterBox 좌표로 변환한 비군중 GT box가 \(y=160,320,480\) 중 하나를 가로지르는 경우다. COCO 매칭을 수행한 뒤 경계 여부와 COCO 객체 크기로 Recall을 집계한다.

~~~bash
"$PY" -B -u "$cross_src/evaluate_cross_area_full.py" "${cross_args[@]}" \
  --pilot-summary "$cross_runs/token-ablation/summary.json" --data "$COCO_PREP/coco2017.yaml" \
  --training-summary "$cross_runs/pool-training/summary.json" \
  --pool-state "$cross_runs/pool-training/pool_state.pt" --out "$cross_runs/val2017"

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -B -u \
  "$cross_src/boundary_object_recall.py" --summary "$cross_runs/val2017/summary.json" \
  --workers 8 --out "$cross_runs/val2017/boundary"
~~~

### 추가 진단과 Fine-tuning

~~~bash
"$PY" -B -u "$cross_src/diagnose_cross_area.py" "${cross_args[@]}" \
  --pilot-summary "$cross_runs/pooling/summary.json" --out "$cross_runs/pooling-diagnosis"

for arm in G4 AvgPool MaxPool SpatialAvgPool; do
  "$PY" -B -u "$cross_src/finetune_cross_area.py" "${cross_args[@]}" "${cross_train[@]}" \
    --epochs 3 --batch-size 8 --seed 42 --arm "$arm" --out "$cross_runs/fine-states/$arm"
done
"$PY" -B -u "$cross_src/evaluate_finetuned.py" "${cross_args[@]}" \
  --states "$cross_runs/fine-states" --pilot-summary "$cross_runs/spatial/summary.json" \
  --maxpool-pilot-summary "$cross_runs/pooling/summary.json" --out "$cross_runs/finetuned"
~~~

## 통합 지연시간 및 메모리 벤치마크 (실측 대기)

기존 파일럿별 시간은 서로 다른 세션에서 측정했으므로 서로 다른 표의 절대 시간을 직접 비교하지 않는다. 전체 AP를 다시 계산하지 않고 여덟 조건을 같은 장비와 이미지, 한 세션에서 측정하는 추가 모드를 제공한다. 위 재현 명령에서 생성한 파일을 사용한다.

~~~bash
"$PY" -B -u "$cross_src/evaluate_cross_area_full.py" "${cross_args[@]}" \
  --pilot-summary "$cross_runs/token-ablation/summary.json" --data "$COCO_PREP/coco2017.yaml" \
  --training-summary "$cross_runs/pool-training/summary.json" \
  --pool-state "$cross_runs/pool-training/pool_state.pt" \
  --benchmark-only --timing-images 100 --warmup 30 --repeats 8 --timing-seed 42 \
  --out "$cross_runs/matched-benchmark"
~~~

출력은 `benchmark.json`, `benchmark.csv`이며 각 모델의 forward/end-to-end p50·p95, CUDA peak allocated와 증가량을 포함한다. 모든 조건에 동일 scorer 파라미터가 상주하는 공용 모델을 사용하므로 절대 할당량에는 G4에서도 scorer 256개가 포함된다. 이 모드는 GPU에서 아직 실행하지 않았다.

대표 개수 비교는 구획의 모양도 바뀌므로 엄밀한 개수만의 효과 또는 1D 대 2D 분할 방식 비교는 아니다. 또한 G4를 포함한 전체 검출기 fine-tuning에서 AP가 하락했으므로 학습 후 구조의 잠재적 이점을 배제할 수 없다. 경계 Recall은 객체 크기에 따라 층화한 보조 지표이며 COCO AP를 대체하지 않는다. [추가 검증 및 크기 보정 분석](../analysis/research-audit.md)
