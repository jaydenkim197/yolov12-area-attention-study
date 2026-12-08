"""Measure equal-grid Spatial AvgPool representative counts on frozen YOLOv12-N."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

from run_cross_area import ATOL, RTOL, SIZE, WEIGHT_SHA, evaluate_coco, forward_tensors, profile_flops, summarize_timing


REFERENCE_ARMS = {"G4": "G4", "R1": "AvgPool", "R4": "SpatialAvgPool"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Physical CUDA GPU index in PCI_BUS_ID order")
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    return args


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_reference(path, device):
    pilot = json.loads(path.read_text(encoding="utf-8"))
    env = pilot["environment"]
    archives = {arm["name"]: arm for arm in pilot["arms"]}
    ids = env["image_ids"]
    if (
        not pilot["parity"]["passed"] or len(ids) != 100 or len(set(ids)) != 100
        or env["checkpoint_sha256"] != WEIGHT_SHA or env["physical_gpu_index"] != device
        or env["imgsz"] != SIZE or env["batch"] != 1
        or env["precision"] != "FP32 (TF32 disabled)" or env["flash_attention"]
        or len(env["p4"]) != 4 or env["p5_areas"] != [1] * 4
        or any((row["height"], row["width"], row["areas"]) != (40, 40, 4) for row in env["p4"])
        or not set(REFERENCE_ARMS.values()) <= archives.keys()
    ):
        raise ValueError("Use the verified spatial pilot and its physical GPU index")
    return env, {name: archives[ref] for name, ref in REFERENCE_ARMS.items()}


def write_report(out, arms):
    rows = []
    baseline = arms[0]
    for arm in arms:
        metrics = arm["metrics"]
        timing = arm["forward"]
        delta_ms = timing["p50_ms"] - baseline["forward"]["p50_ms"]
        rows.append({
            "arm": arm["name"],
            "representatives_per_area": arm["representatives_per_area"],
            "tile_grid": "x".join(map(str, arm["grid"])) if arm["grid"] else "",
            "tokens_per_representative": arm["tokens_per_representative"],
            "kv_tokens_per_query_area": arm["kv_tokens_per_query_area"],
            "map_pct": metrics["map"] * 100,
            "map_vs_g4_pp": (metrics["map"] - baseline["metrics"]["map"]) * 100,
            "ap50_pct": metrics["ap50"] * 100,
            "ap75_pct": metrics["ap75"] * 100,
            "ap_small_pct": metrics["ap_small"] * 100,
            "ap_medium_pct": metrics["ap_medium"] * 100,
            "ap_large_pct": metrics["ap_large"] * 100,
            "forward_p50_ms": timing["p50_ms"],
            "forward_p95_ms": timing["p95_ms"],
            "forward_p50_vs_g4_ms": delta_ms,
            "forward_p50_vs_g4_pct": delta_ms * 100 / baseline["forward"]["p50_ms"],
            "peak_memory_mib": timing["peak_memory_mib"],
            "parameters": arm["parameters"],
            "flops": arm["flops"]["total"],
            "flops_vs_g4_pct": (arm["flops"]["total"] / baseline["flops"]["total"] - 1) * 100,
        })

    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# COCO100 대표 Token 개수별 Ablation",
        "",
        "P4 영역은 모두 10×40 Token입니다. 각 하위 구획의 projected K와 V를 각각 평균했습니다.",
        "",
        "| 모델 | 영역당 대표 Token | 구획 | 대표 Token당 원본 | mAP50–95 | G4 대비 mAP | AP Small | "
        "AP Medium | AP Large | Forward p50/p95 (ms) | Peak (MiB) | Params | FLOPs (G) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {representatives_per_area} | {grid} | {source_tokens} | {map_pct:.4f}% | "
            "{map_vs_g4_pp:+.4f}%p | {ap_small_pct:.4f}% | {ap_medium_pct:.4f}% | {ap_large_pct:.4f}% | "
            "{forward_p50_ms:.3f}/{forward_p95_ms:.3f} | {peak_memory_mib:.2f} | {parameters:,} | {gflops:.6f} |".format(
                **row, grid=row["tile_grid"] or "-", source_tokens=row["tokens_per_representative"] or "-",
                gflops=row["flops"] / 1e9,
            )
        )
    lines.extend(("", "원본 결과, 비교 조건, 샘플별 지연시간은 [summary.json](summary.json)에 있습니다.", ""))
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    reference, archives = read_reference(args.pilot_summary, args.device)
    repo = args.repo.resolve(strict=True)
    weights = Path(reference["checkpoint"]).resolve(strict=True)
    data_file = Path(reference["data"]).resolve(strict=True)
    if file_hash(weights) != WEIGHT_SHA:
        raise ValueError("The pinned YOLOv12-N turbo checkpoint changed")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty evaluation directory")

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
    from cross_area_attention import TOKEN_COUNT_GRIDS, TOKEN_COUNT_MODES, install_cross_area, set_pooling
    from fixed_area_experiment import (
        YOLOV12_COMMIT, attention_modules, batch_tensor, image_paths, time_forward, verify_checkout, write_json,
    )

    verify_checkout(repo)
    if reference["commit"] != YOLOV12_COMMIT or Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("Expected the pinned author checkout")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    block.USE_FLASH_ATTN = False
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if gpu != reference["gpu"] or "RTX 3090" not in gpu:
        raise RuntimeError(f"Use the reference RTX 3090, got {gpu}")

    coco = COCO(reference["annotations"])
    dataset = check_det_dataset(str(data_file), autodownload=False)
    paths = image_paths([Path(dataset["val"])], IMG_FORMATS)
    ids = reference["image_ids"]
    if [int(path.stem) for path in paths] != ids or any(
        coco.imgs[image_id]["file_name"] != path.name for image_id, path in zip(ids, paths, strict=True)
    ):
        raise ValueError("COCO100 paths must match the spatial pilot image IDs")
    sample_seed = 42
    order = random.Random(sample_seed).sample(list(zip(ids, paths, strict=True)), len(paths))
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    inputs = batch_tensor([
        letterbox(image=load_image(path, (coco.imgs[image_id]["height"], coco.imgs[image_id]["width"])))
        for image_id, path in order
    ])

    detector = YOLO(str(weights), task="detect")
    parameters = sum(parameter.numel() for parameter in detector.model.parameters())
    model = detector.model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
    p4, p5 = attention_modules(model, block.AAttn)
    if len(p4) != 4 or len(p5) != 4:
        raise RuntimeError("Expected four P4 and four P5 AAttn modules")
    stock_forwards = [module.forward for module in p4]
    geometry = []

    def record_shape(module, inputs):
        _, channels, height, width = inputs[0].shape
        geometry.append({"channels": channels, "height": height, "width": width, "areas": module.area,
                         "heads": module.num_heads, "head_dim": module.head_dim})

    hooks = [module.register_forward_pre_hook(record_shape) for module in p4]
    try:
        with torch.inference_mode():
            model(inputs[:1].to(device))
    finally:
        for hook in hooks:
            hook.remove()
    if geometry != reference["p4"] or [module.area for module in p5] != reference["p5_areas"]:
        raise RuntimeError(f"P4/P5 geometry differs from the spatial pilot: {geometry}")
    if set(TOKEN_COUNT_GRIDS) != {1, 2, 4, 8, 16} or TOKEN_COUNT_MODES.keys() != TOKEN_COUNT_GRIDS.keys():
        raise RuntimeError("Missing a planned representative-count mode")

    counts = {"G4": 0, **{f"R{count}": count for count in sorted(TOKEN_COUNT_GRIDS)}}
    order_names = list(counts)
    repeat_orders = [order_names[slot:] + order_names[:slot] for slot in (0, 2, 4)]
    driver = subprocess.check_output(
        ["nvidia-smi", "-i", args.device, "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
    ).strip()
    environment = {
        **reference, "driver": driver, "torch": str(torch.__version__),
        "python": sys.version.split()[0], "cuda": torch.version.cuda,
        "timing": {"seed": sample_seed, "image_order": [image_id for image_id, _ in order],
                   "warmup_per_arm": 30, "samples_per_repeat": len(ids), "repeats": len(repeat_orders),
                   "repeat_arm_orders": repeat_orders, "cuda_synchronization": True, "scope": "forward"},
        "flops_convention": (
            "640x640 batch-1 fused forward Conv2d and matrix multiplication plus arithmetic for "
            "projected K/V mean reductions. Multiply and add are counted separately. Common "
            "elementwise, softmax and memory operations are excluded."
        ),
    }
    parity = {"passed": False, "rtol": RTOL, "atol": ATOL, "checks": []}
    summary = {"environment": environment, "references": {"spatial_summary_sha256": file_hash(args.pilot_summary)},
               "parity": parity, "arms": []}

    try:
        with torch.inference_mode():
            parity_inputs = inputs[:20].split(1)
            expected = [[leaf.cpu() for leaf in forward_tensors(model(batch.to(device)))] for batch in parity_inputs]
            install_cross_area(p4, "none")
            for (image_id, _), batch, want in zip(order[:20], parity_inputs, expected, strict=True):
                got = [leaf.cpu() for leaf in forward_tensors(model(batch.to(device)))]
                for leaf, target in zip(got, want, strict=True):
                    torch.testing.assert_close(leaf, target, rtol=RTOL, atol=ATOL)
                parity["checks"].append({"image_id": image_id, "max_abs_error": max(
                    float((leaf - target).abs().max()) for leaf, target in zip(got, want, strict=True)
                )})
            parity["max_abs_error"] = max(check["max_abs_error"] for check in parity["checks"])
            parity["passed"] = True
    finally:
        write_json(out / "parity.json", parity)
        write_json(out / "summary.json", summary)
    print(f"G4 parity passed on {len(parity['checks'])} inputs.", flush=True)
    del expected

    pooled_forwards = [module.forward for module in p4]

    def activate(name):
        count = counts[name]
        set_pooling(p4, TOKEN_COUNT_MODES[count] if count else "none")
        for module, forward in zip(p4, pooled_forwards if count else stock_forwards, strict=True):
            module.forward = forward

    tokens_per_area = geometry[0]["height"] * geometry[0]["width"] // geometry[0]["areas"]
    matrix_cost_per_rep = sum(4 * row["height"] * row["width"] * row["areas"] * row["channels"] for row in geometry)
    base_matrix_flops = None
    sample = inputs[:1].to(device)
    for name, count in counts.items():
        activate(name)
        print(f"Evaluating COCO100: {name}", flush=True)
        metrics, detection_count, predictions = evaluate_coco(
            model, data_file, coco, ids, out / name, args.device, environment["validation_postprocess"],
        )
        predictions_sha = file_hash(predictions)
        if name in archives:
            prior = archives[name]
            if (
                predictions_sha != file_hash(args.pilot_summary.parent / prior["predictions"])
                or metrics != prior["metrics"] or detection_count != prior["prediction_count"]
            ):
                raise RuntimeError(f"{name} predictions or AP diverge from the archived spatial pilot")
        flops = profile_flops(model, sample, geometry, "avg" if count else "none", torch)
        matrix_flops = flops["counted_operators"]["aten::bmm"]
        if base_matrix_flops is None:
            base_matrix_flops = matrix_flops
        if matrix_flops - base_matrix_flops != matrix_cost_per_rep * count:
            raise RuntimeError(f"{name} did not profile the expected extra QK/AV matrix operations")
        grid = TOKEN_COUNT_GRIDS[count] if count else None
        arm = {
            "name": name,
            "representatives_per_area": count,
            "grid": grid,
            "tile_shape": (geometry[0]["height"] // geometry[0]["areas"] // grid[0],
                           geometry[0]["width"] // grid[1]) if grid else None,
            "tokens_per_representative": tokens_per_area // count if count else None,
            "representatives_per_image": geometry[0]["areas"] * count,
            "kv_tokens_per_query_area": tokens_per_area + geometry[0]["areas"] * count,
            "parameters": parameters,
            "flops": flops,
            "metrics": metrics,
            "prediction_count": detection_count,
            "predictions": str(predictions.relative_to(out)),
            "predictions_sha256": predictions_sha,
            "archived_predictions_identical": True if name in archives else None,
        }
        summary["arms"].append(arm)
        write_json(out / name / "result.json", arm)
        write_json(out / "summary.json", summary)
        print(f"{name} mAP50–95: {metrics['map'] * 100:.4f}%", flush=True)
    del sample

    activate("G4")
    detector.predict(inputs[:1], device=args.device, imgsz=SIZE, half=False, verbose=False,
                     **environment["end_to_end_postprocess"])
    backend = detector.predictor.model
    if backend.fp16 or backend.device != device or backend.model is not model:
        raise RuntimeError("Expected the same fused FP32 predictor for every timing arm")
    timings = {name: [] for name in counts}
    timing_args = SimpleNamespace(warmup=30, samples=len(ids), repeats=1)
    for repeat, names in enumerate(repeat_orders, 1):
        for name in names:
            activate(name)
            print(f"Forward timing repeat {repeat}/{len(repeat_orders)}: {name}", flush=True)
            timings[name].append(time_forward(backend, inputs, timing_args))
    for arm in summary["arms"]:
        arm["forward"] = summarize_timing(timings[arm["name"]], torch)
        write_json(out / arm["name"] / "result.json", arm)
    write_json(out / "summary.json", summary)
    write_report(out, summary["arms"])


if __name__ == "__main__":
    main()
