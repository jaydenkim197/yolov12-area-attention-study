# YOLOv12 Area Attention Study

YOLOv12-N의 P4 Attention을 변경한 두 실험의 구현과 COCO 평가 결과를 공유합니다. [Adaptive Area Attention](adaptive/README.md)은 이미지별로 영역 수를 선택합니다. [Cross-Area Attention](cross-area/README.md)은 다른 영역에서 얻은 대표 Key·Value를 Attention 입력에 추가합니다.

## Results

| 실험 | COCO val2017 5,000장 mAP50–95 | 관찰 |
|---|---:|---|
| Adaptive | 고정 L=4 40.2877%, Selector 40.2840% | 정확도는 거의 같았고, 동일 입력의 Forward p50은 9.196 ms에서 9.749 ms로 증가했습니다. |
| Cross-Area | G4 40.2809%, R8 40.2885%, AttentionPool 40.2883% | R8과 AttentionPool의 G4 대비 차이는 각각 +0.0076%p, +0.0074%p였습니다. |

각 행의 결과는 해당 실험에서 실행한 G4를 기준으로 비교합니다. 백본과 검출 가중치를 고정한 전체 검증과 일부 재학습 조건을 각각의 실험 문서에서 설명합니다. PyTorch FP32, 배치 1, RTX 3090에서 측정한 시간은 이 환경의 관측값입니다.

## Audit and remaining experiments

[연구 검증 및 한계](analysis/research-audit.md)에서 기존 CSV의 재분석, 실험 범위 및 추가 검증 우선순위를 확인할 수 있다. `python3 analysis/audit_results.py`는 GPU 없이 공개 결과를 검산한다. 새로 추가된 Cross-Area 통합 지연시간 벤치마크는 GPU 실행이 필요하며 아직 실측 결과를 제공하지 않는다.

## Setup

아래는 NVIDIA GPU가 있는 Linux 환경에서 실행하는 공통 설정입니다. 저장소 루트에서 시작한 뒤 같은 셸에서 각 실험의 명령을 실행합니다. `DEVICE`에 CUDA 장치 번호를 지정할 수 있습니다. Cross-Area의 전체 평가 코드는 파일럿과 동일한 RTX 3090을 확인합니다.

```bash
export STUDY_ROOT="$PWD"
export RUN_ROOT="$STUDY_ROOT/runs"
export PY="$RUN_ROOT/.venv/bin/python"
export AUTHOR_REPO="$RUN_ROOT/yolov12-author"
export WEIGHTS="$RUN_ROOT/assets/yolov12n-turbo.pt"
export COCO_ANNOTATIONS="$RUN_ROOT/data/annotations_trainval2017.zip"
export COCO_PREP="$RUN_ROOT/data/prepared"
export DEVICE="${DEVICE:-0}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export YOLO_CONFIG_DIR="$RUN_ROOT/ultralytics-config"

mkdir -p "$RUN_ROOT/assets" "$RUN_ROOT/data/coco/images"
git clone https://github.com/sunsmarterjie/yolov12.git "$AUTHOR_REPO"
git -C "$AUTHOR_REPO" checkout --detach 64d5ffc6db35a1bde446689ab8450ecd43475e00
python3.12 -m venv "$RUN_ROOT/.venv"
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 torchvision==0.20.1
"$PY" -m pip install -e "$AUTHOR_REPO" \
    numpy==2.2.6 huggingface_hub==0.36.2 pycocotools==2.0.11
"$PY" -m pip check

curl -fL https://github.com/sunsmarterjie/yolov12/releases/download/turbo/yolov12n.pt \
    -o "$WEIGHTS"
printf '%s  %s\n' 37080c2891b94c62998f0bfb552dd70c32f9f2ee36618b9e7b3da49b49e150ac "$WEIGHTS" | sha256sum -c -

curl -fL https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip \
    -o "$RUN_ROOT/data/val2017.zip"
curl -fL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip \
    -o "$COCO_ANNOTATIONS"
unzip -nq "$RUN_ROOT/data/val2017.zip" -d "$RUN_ROOT/data/coco/images"
unzip -nq "$COCO_ANNOTATIONS" -d "$RUN_ROOT/data/coco"
"$PY" "$STUDY_ROOT/adaptive/prepare_coco_validation.py" \
    --coco-root "$RUN_ROOT/data/coco" --output "$COCO_PREP" --seed 42
"$PY" "$STUDY_ROOT/adaptive/prepare_coco_validation.py" --prepare-dev \
    --annotations-zip "$COCO_ANNOTATIONS" --output "$COCO_PREP" \
    --seed 42 --workers 16 --selector-train-count 2000
```

데이터 준비 스크립트는 val2017 전체·파일럿 목록과 서로 겹치지 않는 train2017 개발 500장·학습 2,000장 목록을 생성합니다. NumPy를 2.2.6으로 고정해 저자 평가 코드의 `np.trapz` 호출과 호환합니다.

## Sources

- Tian, Ye & Doermann, *YOLOv12: Attention-Centric Real-Time Object Detectors*, NeurIPS 2025. [논문](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7103444259031cc58051f8c9a4868533-Abstract-Conference.html)
- 실험은 [저자 구현](https://github.com/sunsmarterjie/yolov12/tree/64d5ffc6db35a1bde446689ab8450ecd43475e00), [turbo 체크포인트](https://github.com/sunsmarterjie/yolov12/releases/tag/turbo)와 [COCO 2017](https://cocodataset.org/)을 사용합니다.
