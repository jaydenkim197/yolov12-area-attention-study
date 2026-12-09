# Adaptive Area Attention RTX 3090 결과

YOLOv12-N turbo의 검출기 가중치를 고정했다. P4에서 고정 `L=2·4·8`과 학습형 Selector를 비교했고 P5는 `L=1`로 유지했다. COCO val2017 5,000장에서 공식 mAP50–95를 구했다. 원본 모델과 고정 G4의 검출 상자는 검사한 20장에서 일치했다.

지연시간은 NVIDIA GeForce RTX 3090에서 PyTorch 2.5.1+cu121, CUDA 12.1, 명시적 PyTorch Attention, FP32, 640×640, 배치 1로 측정했다. 측정별 입력 100장에 대해 warm-up 30회 후 100회씩 3번 반복했다. Forward는 입력 전송 이후 모델 출력까지, End-to-end는 메모리에 있는 이미지부터 전처리·전송·추론·NMS를 거쳐 CPU가 검출 상자를 받을 때까지다. [Colab T4 결과](../../README.md#colab-t4-결과) · [공통 이미지 ID](../image_ids/)

## 고정 영역 수

지연시간은 고정 경로의 독립 측정이다. [전체 평가와 지연시간 CSV](fixed_area_results.csv)

| P4 | mAP50–95 (%) | Forward p50 (ms) | End-to-end p50 (ms) |
|---|---:|---:|---:|
| L=2 | 40.2129 | 9.3622 | 15.2808 |
| L=4 | 40.2877 | 9.3350 | 14.9373 |
| L=8 | 40.2055 | 9.3688 | 15.4580 |

## Selector와 동일 입력 G4 비교

지연시간은 두 조건에 같은 100장을 사용한 별도 측정이다. [Selector 비교 CSV](learned_selector_results.csv)

| 조건 | mAP50–95 (%) | Forward p50 (ms) | End-to-end p50 (ms) |
|---|---:|---:|---:|
| 고정 G4 | 40.2877 | 9.1965 | 16.7798 |
| 학습형 Selector | 40.2840 | 9.7495 | 15.8009 |
| 선택 비율을 맞춘 Shuffle 5회 평균 | 40.2392 | — | — |

Selector의 mAP50–95는 G4보다 0.0037%p 낮았다. Forward p50은 0.5530 ms 길었고 End-to-end p50은 0.9789 ms 짧았다. `G4 → Selector → G4`로 다시 측정한 End-to-end p50은 각각 16.9509, 14.2695, 15.5197 ms였다. [전후 교차 측정](paired_timing_crosscheck.json)

Selector는 `L=2·4·8`을 각각 1,737장, 1,771장, 1,492장에서 선택했다. Shuffle의 표준편차는 0.0270%p였다. 실제 선택 비율을 적용한 P4 Attention head당 점수 개수는 평균 766,848개로, 고정 G4의 640,000개보다 19.82% 많았다.

## COCO100 및 개발·학습 자료

고정 경로의 COCO100 mAP50–95는 `L=2·4·8`에서 각각 52.5661%, 52.6782%, 52.6286%였다. Selector의 COCO100 확인 실행은 52.4350%였다. 고정 경로, Selector 그리고 Shuffle의 상세 지표·측정 입력 ID는 원본 기록에서 추출했다. [추가 실행 요약](supplemental-runs.json)

개발용 500장에서 고정 G4는 46.5086%, 8개 후보 Oracle은 `λ=2`에서 47.2029%였다. Oracle의 추정 Forward 비용은 9.2866 ms였다. [Oracle 전체 CSV](oracle_dev_results.csv) · [3개 후보 Oracle](selector_dev_oracle.json)

Selector는 학습용 2,000장에서 학습하고 개발용 500장에서 체크포인트를 골랐다. [RTX 3090 비용표](selector_area_costs.json) · [학습 요약](selector_training_summary.json) · [학습 이력](selector_training_history.json) · [개발셋 경로 분석](selector-dev-routing-diagnostics.json)

[기존 공개 결과 원본 커밋](https://github.com/jaydenkim197/yolov12-area-attention-study/tree/76a40d4244c51a9e12168cf6928d61b6ab07a5d8/adaptive/results)
