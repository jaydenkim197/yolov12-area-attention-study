# Cross-Area Attention · RTX 3090 결과

NVIDIA GeForce RTX 3090에서 실행한 YOLOv12-N turbo 결과다. 평가에 PyTorch 2.5.1+cu121, FP32, 640×640, batch 1을 사용했고 FlashAttention과 TF32를 껐다. 대표 Token을 껐을 때 COCO100 이미지 20장의 원본 G4 대비 최대 절대 오차는 0이었다. COCO100과 val2017에 공통인 100장은 여덟 조건마다 예측이 모두 일치했다. [실행 조건과 동등성 검사](measurement-conditions.json)

## COCO100

| 실험 | 결과 |
| --- | --- |
| G4·AvgPool·MaxPool | AP, p50·p95, Peak Memory, Parameters 및 FLOPs [비교표](coco100-pooling.csv) |
| SpatialAvgPool | 영역당 2×2 대표 Token, 검출 성능과 타 영역 Attention [비교표](coco100-spatial.csv) |
| 대표 Token 수 | G4와 R1·R2·R4·R8·R16 [비교표](coco100-token-count.csv) · [Boundary Recall](coco100-boundary-recall.csv) |
| AttentionPool | G4, AvgPool, 학습한 Scorer 비교 [비교표](coco100-attention-pooling.csv) |
| 동일 조건 Fine-tuning | G4·AvgPool·MaxPool·SpatialAvgPool 3 epoch 학습 전후 [비교표](coco100-finetuned.csv) |
| K/V와 BatchNorm 진단 | [결과 설명](diagnostics.md) · [AvgPool 상대 L2](coco100-avgpool-relative-l2.json) · [K/V·Attention 집계](coco100-attention-diagnostics.json) · [학습 이력과 초기 가중치 대조](coco100-training-diagnostics.json) |

AttentionPool의 Scorer는 개발 세트 손실이 가장 낮았던 epoch 2를 선택했다. 검출기 가중치와 BatchNorm 상태는 Scorer 학습 전후에 동일했다. 타 영역 대표 Token에 배정된 평균 Attention 가중치 합은 AvgPool 0.1921%, AttentionPool 0.5152%였다. Fine-tuning의 네 조건은 각각 마지막 epoch 3을 평가했다. 학습에는 train2017 2,000장, 모델 선택과 학습 진단에는 별도 개발 세트 500장을 사용했다.

## 전체 COCO val2017

공식 검증 이미지 5,000장에서 G4, R1·R2·R4·R8·R16, MaxPool, AttentionPool을 평가했다. G4 대비 R8은 +0.0076%p, AttentionPool은 +0.0074%p, MaxPool은 −10.8940%p였다. [전체 AP 비교표](val2017-comparison.csv) · [Boundary Recall](val2017-boundary-recall.csv) · [Colab T4와 비교](../../README.md#전체-coco-val2017-결과)

## 재현

[루트 준비 절차](../../../README.md#setup)에서 Bash 변수와 COCO 데이터를 준비한다. 이 순서는 `$COCO_PREP/coco100.yaml`, `$COCO_PREP/coco2017.yaml`, `$COCO_PREP/coco/{dev,selector_train}`을 사용한다. AttentionPool 학습과 Fine-tuning에는 별도로 추출한 Dev 500장과 학습 2,000장이 필요하다. 스크립트가 검사하는 비교 조건에 맞춰 같은 RTX 3090 물리 인덱스와 가중치를 모든 단계에 쓰고, 각 단계는 해당 기기에서 생성한 요약 파일을 다음 단계에 넘긴다. 다른 곳에서 복사한 요약에는 원래 절대 경로와 기기 번호가 남아 있을 수 있다.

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
