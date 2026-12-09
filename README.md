# YOLOv12 Area Attention Study

YOLOv12-N의 P4 Attention을 변경한 두 실험의 구현과 COCO 평가 결과를 공유합니다. [Adaptive Area Attention](adaptive/README.md)은 이미지별로 영역 수를 선택합니다. [Cross-Area Attention](cross-area/README.md)은 다른 영역에서 얻은 대표 Key·Value를 Attention 입력에 추가합니다.

## Results

| 실험 | GPU | COCO val2017 5,000장 mAP50–95 | 관찰 |
|---|---|---:|---|
| Adaptive | Colab T4 | 고정 L=4 40.2810%, Selector 40.2471% | End-to-end p50 27.673 → 24.965 ms. [T4 실행 설정](adaptive/results/t4_run_config.json) |
| Adaptive | RTX 3090 | 고정 L=4 40.2877%, Selector 40.2840% | End-to-end p50 16.780 → 15.801 ms. [RTX 3090 결과](adaptive/results/rtx3090/README.md) |
| Cross-Area | Colab T4 | G4 40.2810%, R8 40.2886%, AttentionPool 40.2884% | R8과 AttentionPool은 G4 대비 각각 +0.0076%p, +0.0074%p였습니다. |
| Cross-Area | RTX 3090 | G4 40.2809%, R8 40.2885%, AttentionPool 40.2883% | R8과 AttentionPool은 G4 대비 각각 +0.0076%p, +0.0074%p였습니다. [RTX 3090 결과](cross-area/results/rtx3090/README.md) |

각 행은 해당 장비에서 실행한 G4를 기준으로 비교합니다. 두 장비에서 PyTorch FP32, 640×640, 배치 1 조건으로 평가했습니다. 검출 가중치를 고정한 전체 검증과 일부 재학습 조건은 각 실험 문서에 기록했습니다.

## Setup

Cross-Area T4는 [Colab 재현 노트북](cross-area/README.md#재현)에서 실행합니다. 아래는 NVIDIA GPU가 있는 Linux 환경의 공통 준비 절차입니다. 저장소 루트의 같은 셸에서 설정과 실험 명령을 실행하고, `DEVICE`에 CUDA 장치 번호를 지정합니다.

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
