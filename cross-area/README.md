# Cross-Area Attention

YOLOv12-N turbo의 P4에 다른 영역의 요약 정보를 더해 검출 성능을 비교했다. 각 Query는 자기 영역의 원본 K/V 400개와 이미지 전체의 대표 K/V를 참조한다. P4의 영역 수는 4, P5는 1로 유지한다. \(R\)은 영역당 대표 Token 수로, 각 Query가 참조하는 K/V 수는 \(400 + 4R\)이다.

AvgPool과 MaxPool은 projection을 거친 K와 V를 각각 요약한다. AttentionPool은 P4의 각 AAttn에서 64채널 K에 bias 없는 Linear scorer를 적용하고, 영역 내부 Softmax 가중치로 K와 V를 합산한다. Scorer 가중치 256개를 0으로 초기화해 평균과 같은 출력에서 시작한다. 학습 시 검출기 가중치와 BatchNorm 상태를 고정했다.

[RTX 3090 실험표·학습 기록·재현 명령](results/rtx3090/README.md)

## 전체 COCO val2017 결과

두 실행에서 같은 공식 검증 이미지 5,000장을 640×640, batch 1로 평가했다. PyTorch 2.5.1+cu121의 FP32를 사용했고 FlashAttention과 TF32를 껐다. 검출은 저자 validator, 지표는 COCO bbox evaluator로 계산했다. [RTX 3090 실행 조건](results/rtx3090/measurement-conditions.json) · [Colab T4 실행 조건](results/measurement-conditions.json)

| 조건 | 영역당 대표 Token | RTX 3090 mAP50–95 | Colab T4 mAP50–95 | T4의 G4 대비 |
| --- | ---: | ---: | ---: | ---: |
| G4 | 0 | 40.2809% | 40.2810% | 기준 |
| R1 | 1 | 40.2865% | 40.2866% | +0.0056%p |
| R2 | 2 | 40.2845% | 40.2842% | +0.0033%p |
| R4 | 4 | 40.2799% | 40.2799% | -0.0011%p |
| R8 | 8 | 40.2885% | 40.2886% | +0.0076%p |
| R16 | 16 | 40.2756% | 40.2756% | -0.0054%p |
| MaxPool | 1 | 29.3870% | 29.3870% | -10.8940%p |
| AttentionPool | 1 | 40.2883% | 40.2884% | +0.0074%p |

여덟 조건의 장비 간 mAP 차이는 최대 0.000239%p였다. 아래 파일럿과 Fine-tuning 수치는 Colab T4에서 별도로 실행한 결과다.

Colab T4에서 AttentionPool의 R1 대비 AP 차이는 COCO100에서 +0.0957%p, 전체 val2017에서 +0.0018%p였다. COCO100과 val2017에 겹치는 이미지 100장의 예측은 여덟 조건에서 각각 일치했다. [RTX 3090 객체 크기별 AP](results/rtx3090/val2017-comparison.csv) · [Colab T4 객체 크기별 AP](results/val2017-comparison.csv)

두 실행에서 경계 객체 18,596개의 평균 Recall@0.50–0.95는 G4 72.3661%, AttentionPool 72.4032%였다. IoU 0.50에서 G4는 17,326개, AttentionPool은 17,329개를 검출했다. [RTX 3090 Boundary Recall](results/rtx3090/val2017-boundary-recall.csv) · [Colab T4 Boundary Recall](results/val2017-boundary-recall.csv)

## Colab T4 COCO100 파일럿 결과

| 비교 | 관찰 |
| --- | --- |
| AvgPool과 MaxPool | G4 대비 mAP는 각각 −0.0012%p, −14.0829%p였다. Forward p50은 G4 18.1203 ms, AvgPool 18.8993 ms, MaxPool 25.7165 ms였다. [측정값](results/coco100-pooling.csv) |
| SpatialAvgPool | 2×2 구획의 R4는 R1 대비 타 영역 Attention 합을 0.1921%에서 0.8485%로 높였다. Token당 평균은 0.0640%에서 0.0707%로 증가했고, mAP는 0.0320%p 낮았다. [측정값](results/coco100-spatial.csv) |
| 대표 Token 개수 | R16의 mAP는 52.5813%로 G4 대비 +0.0409%p였다. [측정값](results/coco100-token-count.csv) · [Boundary Recall](results/coco100-boundary-recall.csv) |
| 학습한 AttentionPool | 개발 세트에서 선택한 Scorer는 epoch 2였다. AvgPool 대비 mAP는 +0.0957%p, AP Small은 −0.3194%p였다. Forward p50은 AvgPool 19.0115 ms, AttentionPool 21.2171 ms였다. [측정값](results/coco100-attention-pooling.csv) |
| 동일 조건 Fine-tuning | 3 epoch 후 mAP는 G4 39.1382%, AvgPool 41.4491%, MaxPool 41.4054%, SpatialAvgPool 39.9652%였다. [측정값](results/coco100-finetuned.csv) |

대표 Token을 끈 코드와 원본 G4의 검출 헤드 출력을 20장에서 비교했다. 허용 오차는 atol·rtol 각각 1e−5였고 최대 절대 오차는 0이었다. [K/V 교차 실험과 G4 BatchNorm 진단](results/diagnostics.md)

지연시간은 COCO100에서 워밍업 30회 후 같은 100장을 3회 측정했다. Forward는 GPU 입력 준비 이후 모델 출력까지이며, End-to-end는 메모리에 로드된 이미지의 LetterBox부터 CPU 검출 결과까지다. G4 Forward p50은 실험 단계별로 달랐으므로 같은 CSV 안에서 관측값을 비교한다.

## 재현

RTX 3090의 명령은 [RTX 3090 재현 절차](results/rtx3090/README.md#재현)에 정리했다. Colab T4에서는 아래 순서로 실행한다.

1. Colab에서 [T4 재현 노트북](https://colab.research.google.com/github/jaydenkim197/yolov12-area-attention-study/blob/main/cross-area/cross_area_t4_colab.ipynb)을 열고 런타임의 하드웨어 가속기로 T4 GPU를 선택한다. [노트북 파일](cross_area_t4_colab.ipynb)
2. 전체 셀을 위에서부터 실행한다. 노트북이 저자 코드와 체크포인트를 확인하고 seed 42로 같은 COCO 분할을 준비한다. 이후 T4 파일럿, 진단, 학습, val2017 평가를 실행한다.
3. 내보내기 셀에서 생성한 ZIP과 단계별 완료 기록을 확인한다. 이 게시본은 17개 단계가 완료된 실행에서 생성했다.

실행 환경은 Python 3.12.3, CUDA 12.1, NVIDIA 드라이버 580.82.07이었다. 실험은 [저자 구현](https://github.com/sunsmarterjie/yolov12/tree/64d5ffc6db35a1bde446689ab8450ecd43475e00)과 [turbo 체크포인트](https://github.com/sunsmarterjie/yolov12/releases/tag/turbo)를 사용했다. 논문 Table 1의 YOLOv12-N T4 지연시간 1.62 ms는 TensorRT FP16 조건의 참고값이다. [체크포인트와 데이터 SHA-256](results/measurement-conditions.json)
