"""Run the eight Cross-Area conditions on the official COCO val2017 split."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

from run_cross_area import (
    ATOL, RTOL, SIZE, WEIGHT_SHA, forward_tensors, score_coco_predictions, write_coco_predictions,
)


NAMES = ("G4", "R1", "R2", "R4", "R8", "R16", "MaxPool", "AttentionPool")
METRICS = ("map", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Prepared full val2017 YAML")
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--pool-state", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Physical CUDA index in PCI_BUS_ID order")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=NAMES, action="append", help="Limit run to these conditions")
    parser.add_argument("--benchmark-only", action="store_true", help="Measure all requested arms in one session without repeating AP evaluation")
    parser.add_argument("--timing-images", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timing-seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.timing_images <= 5000 or args.warmup < 1 or args.repeats < 1:
        parser.error("invalid timing settings")
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_references(args):
    pilot = read_json(args.pilot_summary)
    train = read_json(args.training_summary)
    env = pilot["environment"]
    ids = env["image_ids"]
    if (
        not pilot["parity"]["passed"] or len(ids) != 100 or len(set(ids)) != 100
        or env["checkpoint_sha256"] != WEIGHT_SHA or env["physical_gpu_index"] != args.device
        or env["precision"] != "FP32 (TF32 disabled)" or env["flash_attention"]
        or env["batch"] != 1 or env["imgsz"] != SIZE or env["p5_areas"] != [1] * 4
        or len(env["p4"]) != 4 or any((row["height"], row["width"], row["areas"]) != (40, 40, 4)
                                     for row in env["p4"])
    ):
        raise ValueError("Use the verified token-count pilot and its RTX 3090")
    state_sha = sha256(args.pool_state)
    if (
        not train["parity"]["passed"] or train["commit"] != env["commit"]
        or train["checkpoint_sha256"] != WEIGHT_SHA or train["pool_state_sha256"] != state_sha
        or train["frozen_detector_state_sha256_before"] != train["frozen_detector_state_sha256_after"]
        or train["physical_gpu_index"] != args.device
        or not 1 <= train["selected_epoch"] <= train["completed_epochs"] == len(train["history"])
    ):
        raise ValueError("Learned scorer did not match its frozen-detector training archive")
    refs = {arm["name"]: arm for arm in pilot["arms"]}
    if not set(NAMES[:6]) <= refs.keys():
        raise ValueError("Token-count pilot must include G4 and the five AvgPool counts")
    references = {
        "pilot_summary_sha256": sha256(args.pilot_summary),
        "training_summary_sha256": sha256(args.training_summary),
        "pool_state_sha256": state_sha,
        "attention_pool_selected_epoch": train["selected_epoch"],
    }
    return env, refs, train, references


def verify_archived_overlap(records_path, reference, pilot_directory, image_ids):
    """Compare each shared image's ordered detections with the COCO100 archive."""
    path = pilot_directory / reference["predictions"]
    if sha256(path) != reference["predictions_sha256"]:
        raise ValueError(f"Archived COCO100 predictions changed: {path}")
    expected = {image_id: [] for image_id in image_ids}
    actual = {image_id: [] for image_id in image_ids}
    for record in read_json(path):
        expected[record["image_id"]].append(record)
    for record in read_json(records_path):
        if record["image_id"] in actual:
            actual[record["image_id"]].append(record)
    different = sorted(image_id for image_id in image_ids if expected[image_id] != actual[image_id])
    return {"image_count": len(image_ids), "matching_image_count": len(image_ids) - len(different),
            "different_image_ids": different}


def score_full_predictions(annotations, ids, predictions, reference, pilot_summary, pilot_ids):
    """Run the authoritative COCOeval in a separate CPU process."""
    from pycocotools.coco import COCO

    metrics, count = score_coco_predictions(COCO(str(annotations)), ids, predictions)
    overlap = None
    if reference is not None:
        overlap = verify_archived_overlap(predictions, reference, pilot_summary.parent, pilot_ids)
    return metrics, count, sha256(predictions), overlap, time.monotonic()


def write_summary(out, run, arms):
    summary = {**run, "complete": len(arms) == len(NAMES), "arms": arms}
    next_summary = out / ".summary-next.json"
    next_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    next_summary.replace(out / "summary.json")

    baseline = next((arm["metrics"]["map"] for arm in arms if arm["name"] == "G4"), None)
    rows = [
        {
            "arm": arm["name"],
            "representatives_per_area": arm["representatives_per_area"],
            "grid": "x".join(map(str, arm["grid"])) if arm["grid"] else "",
            **{f"{metric}_pct": arm["metrics"][metric] * 100 for metric in METRICS},
            "map_vs_g4_pp": (arm["metrics"]["map"] - baseline) * 100 if baseline is not None else None,
            "parameters": arm["parameters"],
        }
        for arm in arms
    ]
    if not rows:
        return
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# COCO val2017 전체 Cross-Area Attention 비교",
        "",
        "공식 검증 이미지 5,000장에 동일한 YOLOv12-N turbo 가중치와 COCO bbox 설정을 사용했습니다.",
        "",
        "| 모델 | 영역당 대표 Token | 구획 | mAP50–95 | G4 대비 | AP50 | AP75 | AP Small | AP Medium | AP Large | Params |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        delta = f"{row['map_vs_g4_pp']:+.4f}%p" if row["map_vs_g4_pp"] is not None else "—"
        lines.append(
            "| {arm} | {representatives_per_area} | {grid_label} | {map_pct:.4f}% | {delta} | "
            "{ap50_pct:.4f}% | {ap75_pct:.4f}% | {ap_small_pct:.4f}% | {ap_medium_pct:.4f}% | "
            "{ap_large_pct:.4f}% | {parameters:,} |".format(**row, grid_label=row["grid"] or "—", delta=delta)
        )
    lines.extend(("", "[평가 조건과 예측 파일](summary.json)", ""))
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def saved_arms(out):
    arms = {}
    for name in NAMES:
        directory = out / name
        if not directory.exists():
            continue
        arm = read_json(directory / "result.json")
        if (
            arm["name"] != name or arm["predictions"] != f"{name}/val/predictions.json"
            or sha256(out / arm["predictions"]) != arm["predictions_sha256"]
            or set(arm["metrics"]) != set(METRICS)
            or not all(math.isfinite(value) and 0 <= value <= 1 for value in arm["metrics"].values())
        ):
            raise ValueError(f"Completed arm data is invalid: {name}")
        arms[name] = arm
    return arms


def main():
    args = parse_args()
    pilot, pilot_arms, train, refs = read_references(args)
    repo = args.repo.resolve(strict=True)
    data_file = args.data.resolve(strict=True)
    weights = Path(pilot["checkpoint"]).resolve(strict=True)
    annotations = Path(pilot["annotations"]).resolve(strict=True)
    out = args.out.resolve()
    if sha256(weights) != WEIGHT_SHA:
        raise ValueError("The pinned YOLOv12-N turbo checksum changed")
    refs.update({"dataset_yaml_sha256": sha256(data_file), "annotations_sha256": sha256(annotations)})
    out.mkdir(parents=True, exist_ok=True)
    if args.benchmark_only and any(out.iterdir()):
        raise ValueError("Benchmark-only requires a new or empty output directory")
    summary_path = out / "summary.json"
    if not summary_path.exists() and any(out.iterdir()):
        raise ValueError("Use a new output directory or resume this runner's summary")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.nn.modules import block

    from area_oracle import load_image
    from attention_pooling import install_attention_pooling
    from cross_area_attention import TOKEN_COUNT_GRIDS, TOKEN_COUNT_MODES, set_pooling
    from fixed_area_experiment import (
        YOLOV12_COMMIT, attention_modules, batch_tensor, image_paths, verify_checkout, write_json,
    )

    verify_checkout(repo)
    if pilot["commit"] != YOLOV12_COMMIT or Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("Expected the pinned author package")
    block.USE_FLASH_ATTN = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if torch.cuda.get_device_name(device) != pilot["gpu"] or "RTX 3090" not in pilot["gpu"]:
        raise RuntimeError("Expected the same RTX 3090 as the COCO100 pilot")

    coco = COCO(str(annotations))
    dataset = check_det_dataset(str(data_file), autodownload=False)
    validation = dataset["val"]
    sources = [Path(validation)] if isinstance(validation, str) else [Path(path) for path in validation]
    paths = image_paths(sources, IMG_FORMATS)
    ids = sorted(coco.imgs)
    if (
        len(ids) != 5000 or [int(path.stem) for path in paths] != ids
        or any(path.name != coco.imgs[image_id]["file_name"] for image_id, path in zip(ids, paths, strict=True))
        or not set(pilot["image_ids"]) <= set(ids)
        or any(set(train["splits"][name]["image_ids"]) & set(ids) for name in ("train", "dev"))
        or [dataset["names"][idx] for idx in range(len(coco.cats))]
        != [coco.cats[key]["name"] for key in sorted(coco.cats)]
    ):
        raise ValueError("Expected the complete labeled val2017 split with official category order")

    detector = YOLO(str(weights), task="detect")
    model = detector.model
    parameters = sum(parameter.numel() for parameter in model.parameters())
    model = model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
    p4, p5 = attention_modules(model, block.AAttn)
    if len(p4) != 4 or [module.area for module in p5] != pilot["p5_areas"]:
        raise RuntimeError("P4/P5 do not match the verified pilot")
    stock = [module.forward for module in p4]
    queries = install_attention_pooling(p4)
    patched = [module.forward for module in p4]
    vectors = {name: parameter for name, parameter in model.named_parameters() if name.endswith(".pool_query")}
    state = torch.load(args.pool_state, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict) or vectors.keys() != state.keys()
        or any(not torch.is_tensor(value) or value.shape != vectors[name].shape or value.dtype != torch.float32
               or not torch.isfinite(value).all() or not torch.count_nonzero(value)
               for name, value in state.items())
    ):
        raise ValueError("Expected four learned finite FP32 scorer vectors")

    pooling = {
        "G4": "none", **{f"R{n}": mode for n, mode in TOKEN_COUNT_MODES.items()},
        "MaxPool": "max", "AttentionPool": "attention",
    }
    if set(pooling) != set(NAMES):
        raise RuntimeError("Representative-count configuration changed")

    def activate(name, *, native_g4=True):
        set_pooling(p4, pooling[name])
        forwards = stock if name == "G4" and native_g4 else patched
        for module, forward in zip(p4, forwards, strict=True):
            module.forward = forward

    env = {key: value for key, value in pilot.items()
           if key not in {"timing", "flops_convention", "pilot_summary_sha256", "expected_cross_area_bmm_delta"}}
    env.update({
        "data": str(data_file), "annotations": str(annotations), "image_ids": ids, "split": "val2017",
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "python": sys.version.split()[0],
    })
    if summary_path.exists():
        previous = read_json(summary_path)
        if previous["environment"] != env or previous["references"] != refs or not previous["parity"]["passed"]:
            raise ValueError("Resumption changed the dataset, model, or CUDA settings")
        parity = previous["parity"]
    else:
        parity_ids = pilot["image_ids"][:20]
        paths_by_id = dict(zip(ids, paths, strict=True))
        letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
        max_error = 0.0
        with torch.inference_mode():
            for image_id in parity_ids:
                image = coco.imgs[image_id]
                sample = batch_tensor([letterbox(image=load_image(
                    paths_by_id[image_id], (image["height"], image["width"]),
                ))]).to(device)
                activate("G4")
                expected = forward_tensors(model(sample))
                activate("G4", native_g4=False)
                actual = forward_tensors(model(sample))
                for result, target in zip(actual, expected, strict=True):
                    torch.testing.assert_close(result, target, rtol=RTOL, atol=ATOL)
                    max_error = max(max_error, float((result - target).abs().max()))
        parity = {"passed": True, "image_ids": parity_ids, "max_abs_error": max_error, "rtol": RTOL, "atol": ATOL}

    with torch.no_grad():
        for name, parameter in vectors.items():
            parameter.copy_(state[name])

    if args.benchmark_only:
        from benchmark_matched import benchmark_matched
        benchmark_matched(args, detector, model, activate, coco, ids, paths, env, refs, parity, out, NAMES)
        return

    run = {"environment": env, "references": refs, "parity": parity, "planned_arms": list(NAMES)}
    results = saved_arms(out)
    write_summary(out, run, [results[name] for name in NAMES if name in results])
    pending = {}

    def publish(future):
        name, temporary, started, arm = pending.pop(future)
        metrics, count, predictions_sha256, overlap, finished = future.result()
        if set(metrics) != set(METRICS) or not all(
            math.isfinite(value) and 0 <= value <= 1 for value in metrics.values()
        ):
            raise RuntimeError(f"{name} did not return complete COCO AP metrics")
        arm.update(metrics=metrics, prediction_count=count, predictions_sha256=predictions_sha256,
                   evaluation_wall_seconds=finished - started)
        if overlap is not None:
            arm["pilot_overlap"] = overlap
        write_json(temporary / "result.json", arm)
        temporary.rename(out / name)
        results[name] = arm
        write_summary(out, run, [results[completed] for completed in NAMES if completed in results])
        print(f"{name} full val2017 mAP50–95: {100 * metrics['map']:.4f}%", flush=True)

    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as scorer:
        for name in NAMES:
            if args.arm and name not in args.arm:
                continue
            if name in results:
                print(f"Reusing verified {name}", flush=True)
                continue
            activate(name)
            print(f"Evaluating full val2017: {name}", flush=True)
            temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=out))
            started = time.monotonic()
            predictions = write_coco_predictions(
                model, data_file, ids, temporary, args.device, env["validation_postprocess"], skip_native_ap=True,
            )
            count_per_area = int(name[1:]) if name.startswith("R") else int(name != "G4")
            arm = {
                "name": name, "pooling": pooling[name], "representatives_per_area": count_per_area,
                "grid": TOKEN_COUNT_GRIDS[count_per_area] if name.startswith("R") else None,
                "predictions": (Path(name) / predictions.relative_to(temporary)).as_posix(),
                "parameters": parameters + (sum(query.numel() for query in queries) if name == "AttentionPool" else 0),
                "inference_wall_seconds": time.monotonic() - started,
                "native_eval_json_skipped": True,
            }
            future = scorer.submit(
                score_full_predictions, annotations, ids, predictions, pilot_arms.get(name),
                args.pilot_summary, pilot["image_ids"],
            )
            pending[future] = name, temporary, started, arm
            print(f"{name} predictions ready, scoring with COCOeval", flush=True)
            for completed in tuple(pending):
                if completed.done():
                    publish(completed)
        for completed in as_completed(tuple(pending)):
            publish(completed)


if __name__ == "__main__":
    main()
