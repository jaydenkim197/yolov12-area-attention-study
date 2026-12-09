# Cross-Area COCO100 진단

아래 결과는 Colab NVIDIA T4에서 동일한 YOLOv12-N turbo와 COCO100으로 재현했다. [실행 조건](measurement-conditions.json)

## 대표 K/V의 Pooling 조합

| 대표 K | 대표 V | mAP50–95 |
| --- | --- | ---: |
| 원본 G4 | 원본 G4 | 52.5404% |
| AvgPool | AvgPool | 52.5392% |
| MaxPool | AvgPool | 51.8746% |
| AvgPool | MaxPool | 52.5537% |
| MaxPool | MaxPool | 38.4575% |

K와 V에 동시에 MaxPool을 적용했을 때 성능 하락이 가장 컸다. 두 효과를 각각 AvgPool에서 바꿨을 때와 비교한 상호작용은 -13.4316%p였다.

원본 G4의 중간 특징을 고정한 비교에서 타 영역 대표 Token의 평균 Attention 가중치 합은 AvgPool 0.1923%, MaxPool 2.8310%였다. 균등 배분 기준은 0.7426%였다. MaxPool의 대표 K와 V의 평균 L2 norm은 원본 Token 평균의 각각 2.54배, 2.60배였다. Attention 출력의 평균 상대 L2 변화는 AvgPool 0.1672%, MaxPool 41.3021%였다. 벡터 크기와 방향이 각각 기여한 정도는 이 실험에서 확인되지 않았다. [AvgPool 블록별 상대 L2](coco100-avgpool-relative-l2.json)

## G4 Fine-tuning의 BatchNorm 진단

3 epoch 학습 후 G4의 COCO100 mAP50–95가 13.4022%p 떨어졌다. 초기·학습 후 가중치와 BatchNorm running statistics를 교차해 영향을 확인했다. 통계를 재계산할 때는 가중치를 고정하고 기존 학습 이미지 2,000장을 같은 순서와 배치 8로 사용했다.

| 가중치 | BatchNorm 통계 | COCO100 mAP50–95 | 개발 500장 loss |
| --- | --- | ---: | ---: |
| 초기 | 초기 | 52.5404% | 3.132708 |
| 학습 후 | 학습 후 | 39.1382% | 3.894318 |
| 학습 후 | 초기 | 23.3516% | 5.694801 |
| 초기 | 학습 후 | 32.4453% | 4.527151 |
| 초기 | 초기 가중치로 재계산 | 51.3911% | 3.171913 |
| 학습 후 | 학습 후 가중치로 재계산 | 40.4665% | 3.867171 |

학습 후 가중치의 BatchNorm 통계를 재계산하면 mAP가 1.3283%p 회복됐다. 각 가중치에 맞춰 통계를 재계산한 뒤에도 초기 가중치와 학습 후 가중치 사이에 10.9246%p 차이가 남았다. 이 조건에서는 BatchNorm 통계 재계산으로 하락분의 일부만 회복됐다. [Fine-tuning 전체 지표](coco100-finetuned.csv)
