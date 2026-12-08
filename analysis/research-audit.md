# 연구 검증 및 남은 실험 (2026-12-09)

기준: main의 공개 코드, CSV, JSON 및 이미지 ID 목록. 아래 추가 계산은 기존 집계 결과에 대한 기술적 재분석이며 새로운 GPU 실험이 아니다.

## 확인된 범위

- Adaptive: 고정 L=2/4/8 전체 검증, 8개 후보 개발 Oracle, 3개 후보 Selector 학습, 전체 검증 및 ratio-matched shuffle 5회.
- Cross-Area: 원본 동등성, Avg/Max 및 K/V 교차 진단, Spatial Avg R1/2/4/8/16, 전체 검출기 fine-tuning 및 BN 교차 진단, 고정 검출기 Linear scorer 학습, 8개 조건 전체 검증, 경계·크기별 Recall.
- 이미지 ID 검산: 개발 500, 학습 2,000, val2017 5,000은 서로 중복되지 않으며, pilot 100은 전체 검증의 부분집합이다. 따라서 pilot과 전체 결과는 독립 반복 실험이 아니다.
- Adaptive와 Cross-Area의 G4 AP는 각각 40.2877%, 40.2809%로 다르다. 각 실험 자체 기준군만 사용한다.

## 추가 분석: Adaptive

개발셋의 선택된 epoch 18에서 경로 정확도 34.0%, 최빈 라벨 기준 34.2% (171/500). 학습 CE는 epoch 1→20에서 1.1141→0.6246, 개발 CE는 1.1048→1.3276이다. 과적합 가능성이 있으나 AP와 비용은 분류 정확도와 별개다. 선택된 개발 비용 2.028668, 해당 Oracle 비용 2.010663이다. Oracle은 정답 기반 비용 선택이며 AP의 엄밀한 상한은 아니다.

전체 val2017 선택 횟수에서 계산한 head당 P4 점수 수는 평균 766,848개로 고정 G4보다 19.82% 많다. matched forward p50은 9.1965→9.7495 ms (+6.01%). end-to-end p50은 16.7798→15.8009 ms였지만 별도 전후 비교에서도 G4가 변동했으므로 안정적인 개선이나 원인을 입증하지 않는다. isolated fixed CSV와 matched README 표의 지연시간은 서로 다른 측정이다.

## 추가 분석: 경계 객체 크기 보정

COCO val2017 공개 Recall CSV에서 경계 객체 18,596개의 small/medium/large 비율은 16.30/38.93/44.77%, 비경계 17,739개는 68.96/29.05/2.00%이다. 두 집단의 원시 Recall을 직접 비교하면 객체 크기 구성이 다르다. 전체 비군중 GT 36,335개의 크기 비율(42.009/34.105/23.886%)을 공통 가중치로 적용해 각 집단의 크기별 평균 Recall@0.50–0.95를 표준화했다.

| 모델 | 전체 AP Δ (%p) | 경계 TP@.50 순증 | 비경계 TP@.50 순증 | 경계 small TP@.50 순증 | 크기보정 경계 Recall Δ (%p) | 크기보정 비경계 Recall Δ (%p) |
|---|---:|---:|---:|---:|---:|---:|
| G4 | 0 | 0 | 0 | 0 | 0 | 0 |
| R1 | +0.0056 | -1 | 0 | -1 | +0.0047 | -0.0004 |
| R2 | +0.0035 | 0 | +1 | 0 | +0.0031 | +0.0029 |
| R4 | -0.0011 | 0 | -1 | 0 | -0.0016 | -0.0175 |
| R8 | +0.0076 | -1 | +2 | -3 | -0.0008 | -0.0032 |
| R16 | -0.0053 | +3 | +4 | -2 | -0.0390 | -0.0047 |
| MaxPool | -10.8940 | -1380 | -1296 | -185 | -6.7719 | -7.2058 |
| AttentionPool | +0.0074 | +3 | -5 | 0 | +0.0563 | -0.0054 |

순증은 집계 수 차이이며 새로 검출한 객체의 ID 개수와는 다르다. 크기 표준화 후에도 개선은 미미하다. 집계 데이터만으로 paired bootstrap, 개별 GT의 검출 전환, 통계적 유의성은 계산할 수 없다. 경계 위치는 입력 좌표 기준 proxy이지 실제 receptive field 경계가 아니다. 검산: `python3 analysis/audit_results.py`.

## 남은 검증 (우선순위)

| 우선 | 실험 | 상태 / 판단 기준 |
|---|---|---|
| 1 | 8개 Cross-Area 조건 통합 latency/peak memory | benchmark-only 코드 추가, GPU 실측 대기. 같은 GPU/입력/정밀도에서 순서 균형화, p50/p95와 raw samples 저장. |
| 2 | Adaptive profiling | 대기. P4 각 블록, selector pooling/MLP, argmax().item() 동기화, 전처리 및 NMS 분리. 고정 경로의 latency 차이가 작으므로 실제 비용을 우선 검증. |
| 3 | Fine-tuning baseline 복구 | 대기. 원본 trainer와 동일한 optimizer/warmup/schedule/EMA 설정을 확인하고 G4에서 낮은 LR, 동결 범위, 개발 AP 기반 checkpoint 선택을 실험. G4가 심하게 악화되는 레시피로 구조 우열을 결론 내리지 않는다. 동일 초기값/데이터/seed/학습 budget을 적용하고 최소 3 seed를 권장. |
| 4 | 독립 분할 ablation | 대기. R4 고정에서 1D 연속 4분할 vs 2D 2×2 구획 비교. 대표 개수 sweep은 구획 모양도 바뀌므로 개수만의 순수 효과가 아니다. |
| 5 | 학습형 pooling 구조 비교 | 대기. 현재는 64차원 projected K에 bias-free Linear scorer만 실험했다. MLP hidden 16/32/64 및 selector GAP/2×2/4×4 비교는 미실행. 개발셋에서 결정하고 최종 평가를 분리. |
| 6 | paired uncertainty 및 경계 분석 | 대기. 동일 이미지의 예측 JSON과 COCO GT를 보존한 뒤 이미지 단위 paired bootstrap AP/Recall CI, GT ID 전환 분석. 반복 학습 분산과 평가 표본 불확실성을 구분. |
| 7 | 관련 연구 및 결합 | 대기. 관련 regional/global token 연구와 novelty를 검토. 결합은 명시적으로 보류하며, 진행 시 동일 baseline의 2×2 factorial (G4, Adaptive, Cross-Area, Both). |

Max K/V 크기 대 방향을 분리하는 norm-matched 대조, own-area 대표 제외, Global P4 L=1 비교, FP16/FlashAttention 호환 및 모델 규모 확장은 후속 연구 후보이다. 기존 코드는 FP32 전용 Cross-Area이며 paper의 TensorRT FP16 latency와 직접 비교하지 않는다.

공개 저장소에는 예측 JSON, 원시 GPU 로그, 학습 체크포인트, 모든 parity 원본 기록이 포함되지 않아 독립 재검증은 원래 실행 환경의 산출물 또는 재실행이 필요하다. 현재 결과는 해당 checkpoint와 실험 환경에서 실질적 AP 개선을 관찰하지 못했다는 결론까지만 지지한다.
