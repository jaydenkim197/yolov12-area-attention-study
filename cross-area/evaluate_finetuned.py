"""Compare fixed-epoch Cross-Area fine-tunes on the original held-out COCO100."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from run_cross_area import ARMS, SPATIAL_ARMS, SIZE, WEIGHT_SHA, evaluate_coco


FINETUNE_ARMS = {**ARMS, **SPATIAL_ARMS}
METRICS = {
    "map": "mAP50–95",
    "ap_small": "AP Small",
    "ap_medium": "AP Medium",
    "ap_large": "AP Large",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).resolve().parent.parent / "adaptive")
    parser.add_argument("--states", type=Path, required=True, help="Directory containing one training run per arm")
    parser.add_argument("--pilot-summary", type=Path, required=True, help="Original spatial COCO100 summary")
    parser.add_argument("--maxpool-pilot-summary", type=Path, required=True, help="Original Avg/Max COCO100 summary")
    parser.add_argument("--out", type=Path, required=True, help="New or empty evaluation directory")
    parser.add_argument("--device", required=True, help="The original physical RTX 3090 index")
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_untrained(args):
    spatial = read_json(args.pilot_summary)
    maxpool = read_json(args.maxpool_pilot_summary)
    env = spatial["environment"]
    shared = (
        "commit", "checkpoint_sha256", "image_ids", "gpu", "physical_gpu_index", "precision", "batch",
        "imgsz", "attention_backend", "flash_attention", "p5_areas", "validation_postprocess",
    )
    if not spatial["parity"]["passed"] or not maxpool["parity"]["passed"]:
        raise ValueError("Both reference runs must have passed G4 parity")
    if any(env[key] != maxpool["environment"][key] for key in shared):
        raise ValueError("The untrained reference runs have different evaluation conditions")
    ids = env["image_ids"]
    if (
        len(ids) != 100 or len(set(ids)) != 100 or env["physical_gpu_index"] != args.device
        or env["precision"] != "FP32 (TF32 disabled)" or env["flash_attention"]
        or env["batch"] != 1 or env["imgsz"] != SIZE or env["checkpoint_sha256"] != WEIGHT_SHA
    ):
        raise ValueError("The requested evaluation does not match the verified COCO100 pilot")

    before = {arm["name"]: arm["metrics"] for arm in spatial["arms"]}
    before["MaxPool"] = next(arm["metrics"] for arm in maxpool["arms"] if arm["name"] == "MaxPool")
    if set(before) != set(FINETUNE_ARMS):
        raise ValueError("The reference results must cover all four pre-training arms")
    return env, before


def read_trained(states, heldout_ids):
    trained = {}
    for arm in FINETUNE_ARMS:
        directory = states / arm
        summary = read_json(directory / "summary.json")
        checkpoint = directory / "state_dict.pt"
        if (
            summary["arm"] != arm or summary["checkpoint_sha256"] != WEIGHT_SHA
            or not summary["completed_epochs"] or len(summary["history"]) != summary["completed_epochs"]
            or sha256(checkpoint) != summary["state_dict_sha256"]
        ):
            raise ValueError(f"{arm}: training summary and final state do not match")
        trained[arm] = (summary, checkpoint)

    baseline = trained["G4"][0]
    train_ids, dev_ids = (baseline["splits"][name]["image_ids"] for name in ("train", "dev"))
    train_set, dev_set, heldout = set(train_ids), set(dev_ids), set(heldout_ids)
    if (
        not train_set or not dev_set or len(train_set) != len(train_ids) or len(dev_set) != len(dev_ids)
        or train_set & dev_set or heldout & (train_set | dev_set)
    ):
        raise ValueError("Training, development and COCO100 must have disjoint image IDs")
    order = [epoch["train_order_sha256"] for epoch in baseline["history"]]
    for arm, (summary, _) in trained.items():
        for key in ("recipe", "splits", "initial_state_sha256", "completed_epochs"):
            if summary[key] != baseline[key]:
                raise ValueError(f"{arm}: {key} differs from the G4 training run")
        if [epoch["train_order_sha256"] for epoch in summary["history"]] != order:
            raise ValueError(f"{arm}: training image order differs from G4")
    return trained


def metrics_rows(arms):
    baseline = next(arm["after"] for arm in arms if arm["name"] == "G4")
    rows = []
    for arm in arms:
        for metric, label in METRICS.items():
            before, after, g4 = (source[metric] for source in (arm["before"], arm["after"], baseline))
            if any(value is None or not math.isfinite(value) or not 0 <= value <= 1 for value in (before, after, g4)):
                raise ValueError(f"Invalid {label} metric for {arm['name']}")
            rows.append({
                "arm": arm["name"],
                "metric": label,
                "before_pct": before * 100,
                "after_pct": after * 100,
                "change_pp": (after - before) * 100,
                "vs_finetuned_g4_pp": (after - g4) * 100,
            })
    return rows


def write_report(out, arms):
    rows = metrics_rows(arms)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 동일 조건 Fine-tuning 비교",
        "",
        "같은 COCO100에서 초기 모델과 마지막 epoch 모델을 비교했습니다.",
        "",
        "| 조건 | 지표 | 학습 전 | 학습 후 | 학습 전후 차이 | 학습한 G4 대비 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {metric} | {before_pct:.4f}% | {after_pct:.4f}% | "
            "{change_pp:+.4f}%p | {vs_finetuned_g4_pp:+.4f}%p |".format(**row)
        )
    lines.extend(("", "학습 설정, 최종 체크포인트, 이미지 ID와 원본 지표는 [summary.json](summary.json)에 있습니다.", ""))
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    env, before = read_untrained(args)
    trained = read_trained(args.states, env["image_ids"])
    repo = args.repo.resolve(strict=True)
    weights = Path(env["checkpoint"]).resolve(strict=True)
    if sha256(weights) != WEIGHT_SHA:
        raise ValueError("The pinned YOLOv12-N turbo checkpoint hash changed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty evaluation directory: {out}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.nn.modules import block

    from cross_area_attention import install_cross_area
    from fixed_area_experiment import YOLOV12_COMMIT, attention_modules, verify_checkout, write_json

    verify_checkout(repo)
    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The pinned author package was not imported")
    block.USE_FLASH_ATTN = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if gpu != env["gpu"] or "RTX 3090" not in gpu:
        raise ValueError(f"Use the pilot RTX 3090, got {gpu}")

    ids = env["image_ids"]
    coco = COCO(env["annotations"])
    baseline = trained["G4"][0]
    report = {
        "environment": {
            **{key: env[key] for key in (
                "imgsz", "batch", "image_ids", "precision", "flash_attention", "attention_backend",
                "validation_postprocess", "data", "annotations", "checkpoint_sha256",
            )},
            "gpu": gpu, "physical_gpu_index": args.device, "commit": YOLOV12_COMMIT,
            "torch": torch.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0],
        },
        "references": {
            "spatial_pilot_sha256": sha256(args.pilot_summary),
            "maxpool_pilot_sha256": sha256(args.maxpool_pilot_summary),
        },
        "training": {key: baseline[key] for key in ("recipe", "splits", "initial_state_sha256", "completed_epochs")},
        "arms": [],
    }
    output_path = out / "summary.json"
    write_json(output_path, report)

    for name, pooling in FINETUNE_ARMS.items():
        training, checkpoint = trained[name]
        print(f"Evaluating fine-tuned {name}", flush=True)
        model = YOLO(str(weights), task="detect").model.float()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError(f"{name}: expected a plain state_dict")
        model.load_state_dict(state, strict=True)
        del state

        model = model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
        p4, p5 = attention_modules(model, block.AAttn)
        if pooling != "none":
            install_cross_area(p4, pooling)
        if len(p4) != 4 or len(p5) != 4:
            raise RuntimeError("Attention geometry differs from the original pilot")

        metrics, count, prediction_file = evaluate_coco(
            model, Path(env["data"]), coco, ids, out / name, args.device, env["validation_postprocess"],
        )
        result = {
            "name": name,
            "pooling": pooling,
            "before": before[name],
            "after": metrics,
            "training": {key: training[key] for key in ("state_dict_sha256", "history")},
            "prediction_count": count,
            "predictions": str(prediction_file.relative_to(out)),
        }
        write_json(out / name / "result.json", result)
        report["arms"].append(result)
        write_json(output_path, report)
        print(f"{name} mAP50–95: {metrics['map']*100:.4f}%", flush=True)
        del model
        torch.cuda.empty_cache()

    write_report(out, report["arms"])


if __name__ == "__main__":
    main()
