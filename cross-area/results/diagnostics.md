# Cross-Area COCO100 진단

## 대표 K/V의 Pooling 조합

동일한 YOLOv12-N turbo와 COCO100에서 K와 V의 Pooling 방식을 교차했다. AvgPool의 mAP50–95는 52.5392%였다. K·V 모두 MaxPool할 때 성능 하락이 가장 컸다.

| 대표 K | 대표 V | mAP50–95 |
| --- | --- | ---: |
| AvgPool | AvgPool | 52.5392% |
| MaxPool | AvgPool | 51.8746% |
| AvgPool | MaxPool | 52.5537% |
| MaxPool | MaxPool | 38.4575% |

같은 원본 특징에서 다른 영역의 대표 Token이 받은 평균 Softmax 질량은 AvgPool에서 0.1923%, MaxPool에서 2.8310%였다. MaxPool의 대표 K와 V의 평균 벡터 크기는 원본 Token 평균의 각각 2.54배와 2.60배였다. 이 대조에서는 벡터 크기와 방향의 효과를 따로 분리하지 않았다.

## G4 Fine-tuning의 BatchNorm 진단

G4의 초기 가중치와 Fine-tuning 가중치를 다시 평가해 기존 COCO100 예측과 일치하는지 검사했다. Cross-Area 모듈을 추가하지 않은 G4에서 가중치와 BatchNorm running statistics를 교차했다. 통계 재계산에는 기존 학습 2,000장의 같은 순서와 batch 8을 사용했다. 두 경우 모두 가중치는 고정했다.

| 가중치 | BatchNorm 통계 | COCO100 mAP50–95 | 개발 500장 loss |
| --- | --- | ---: | ---: |
| 초기 | 초기 | 52.5404% | 3.132708 |
| 학습 후 | 학습 후 | 38.7327% | 3.946817 |
| 학습 후 | 초기 | 21.4721% | 5.826542 |
| 초기 | 학습 후 | 21.0630% | 5.573134 |
| 초기 | 각각 재계산 | 51.3911% | 3.171913 |
| 학습 후 | 각각 재계산 | 38.9148% | 3.922363 |

학습 후 가중치에 맞춰 BatchNorm 통계를 재계산하자 AP가 0.1821%p 개선됐다. 통계를 각각 재계산한 두 모델의 AP 차이는 12.4763%p였다. 이 차이는 seed 42와 3 epoch의 해당 학습 조건에서 관찰했다.

[Fine-tuning 전후 전체 지표](coco100-finetuned.csv)
