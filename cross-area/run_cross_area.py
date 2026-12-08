"""Run a paired COCO100 inference-only Cross-Area Attention pilot."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace


ARMS = {"G4": "none", "AvgPool": "avg", "MaxPool": "max"}
SPATIAL_ARMS = {"G4": "none", "AvgPool": "avg", "SpatialAvgPool": "spatial_avg"}
REPRESENTATIVES_PER_AREA = {"none": 0, "avg": 1, "max": 1, "spatial_avg": 4}
WEIGHT_SHA = "37080c2891b94c62998f0bfb552dd70c32f9f2ee36618b9e7b3da49b49e150ac"
SIZE = 640
RTOL = ATOL = 1e-5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Pinned YOLOv12 author checkout")
    parser.add_argument("--helpers", type=Path, default=Path(__file__).resolve().parent.parent / "adaptive",
                        help="Location of the existing evaluation helpers")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Existing COCO100 validation YAML")
    parser.add_argument("--annotations", type=Path, required=True, help="Official COCO val2017 JSON")
    parser.add_argument("--out", type=Path, required=True, help="New or empty Cross-Area output directory")
    parser.add_argument("--device", required=True, help="Physical RTX 3090 index in PCI_BUS_ID order")
    parser.add_argument("--experiment", choices=("pooling", "spatial"), default="pooling")
    parser.add_argument("--pilot-summary", type=Path, help="Previous COCO100 summary to verify spatial run comparability")
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    if args.experiment == "spatial" and args.pilot_summary is None:
        parser.error("--experiment spatial requires --pilot-summary")
    return args


def forward_tensors(output):
    import torch

    if torch.is_tensor(output):
        return [output]
    if isinstance(output, dict):
        output = output.values()
    return [leaf for child in output for leaf in forward_tensors(child)]


def summarize_timing(repeats, torch):
    samples = [sample for repeat in repeats for sample in repeat["latencies_ms"]]
    p50, p95 = torch.tensor(samples).quantile(torch.tensor([0.50, 0.95])).tolist()
    return {
        "mean_ms": fmean(samples),
        "p50_ms": p50,
        "p95_ms": p95,
        "peak_memory_mib": max(repeat["gpu_peak_allocated_mib"] for repeat in repeats),
        "peak_increment_mib": max(repeat["gpu_peak_increment_mib"] for repeat in repeats),
        "scope": repeats[0]["scope"],
        "memory_scope": repeats[0]["memory_scope"],
        "repeats": repeats,
    }


def profile_flops(model, sample, geometry, pooling, torch):
    # The PyTorch profiler assigns FLOPs to the matrix/convolution primitives.
    # Use those leaf operators once, then account for the two new reductions.
    operators = {"aten::conv2d", "aten::mm", "aten::bmm", "aten::addmm"}
    with torch.inference_mode(), torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True,
    ) as profile:
        model(sample)
        torch.cuda.synchronize(sample.device)
    counted = {
        event.key: int(event.flops)
        for event in profile.key_averages()
        if event.key in operators and event.flops
    }
    if "aten::conv2d" not in counted or "aten::bmm" not in counted:
        raise RuntimeError(f"FLOP profiler did not capture both Conv2d and BMM: {counted}")
    # One add per extra element and one scale per mean, per channel, for K and V.
    mean_ops = sum(2 * item["channels"] * item["height"] * item["width"] for item in geometry)
    max_comparisons = sum(
        2 * item["channels"] * (item["height"] * item["width"] - item["areas"])
        for item in geometry
    )
    pool_flops = mean_ops if pooling in ("avg", "spatial_avg") else 0
    return {
        "counted_operators": counted,
        "avg_pool_flops": pool_flops,
        "max_pool_comparisons": max_comparisons if pooling == "max" else 0,
        "total": sum(counted.values()) + pool_flops,
    }


def write_coco_predictions(model, data_file, ids, arm_dir, device, validation_post, *, skip_native_ap=False):
    """Run the author validator and save its unmodified post-NMS predictions."""
    from fixed_area_experiment import write_json
    from ultralytics.models.yolo.detect.val import DetectionValidator

    if skip_native_ap:
        class PredictionsValidator(DetectionValidator):
            def eval_json(self, stats):
                # The author validator has already saved its official prediction JSON.
                return stats

        validator_type = PredictionsValidator
    else:
        validator_type = DetectionValidator

    validator = validator_type(
        save_dir=arm_dir / "val",
        args=dict(
            task="detect", mode="val", data=str(data_file), split="val", rect=False,
            cache=False, imgsz=SIZE, batch=1, device=device, half=False, workers=0,
            save_json=True, plots=False, **validation_post,
        ),
    )
    validator(model=model)
    evaluated_ids = {int(Path(path).stem) for path in validator.dataloader.dataset.im_files}
    if evaluated_ids != set(ids) or not validator.is_coco or int(validator.nt_per_class.sum()) == 0:
        raise RuntimeError("Author validator did not evaluate the exact labeled COCO split")
    path = validator.save_dir / "predictions.json"
    if not path.exists():
        write_json(path, [])
    return path


def score_coco_predictions(coco, ids, path):
    from area_oracle import coco_metrics

    records = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = set(ids)
    if any(row["image_id"] not in expected_ids or row["category_id"] not in coco.cats for row in records):
        raise RuntimeError("Unexpected image/category IDs in prediction JSON")
    measured = coco_metrics(coco, ids, records)
    metrics = {name: measured[key] for name, key in (
        ("map", "mAP50-95"), ("ap_small", "AP_small"), ("ap_medium", "AP_medium"),
        ("ap_large", "AP_large"), ("ap50", "AP50"), ("ap75", "AP75"),
    )}
    return metrics, len(records)


def evaluate_coco(model, data_file, coco, ids, arm_dir, device, validation_post):
    """Evaluate the exact COCO split with the author validator and COCOeval."""
    path = write_coco_predictions(model, data_file, ids, arm_dir, device, validation_post)
    metrics, count = score_coco_predictions(coco, ids, path)
    return metrics, count, path


def check_spatial_geometry(torch):
    from cross_area_attention import _append_representatives

    # Values encode image, area, row, and column, so the reference detects
    # shuffled quadrants, row-major chunking instead of 2-D, or batch leakage.
    image = torch.arange(2).view(2, 1, 1, 1, 1) * 10000
    area = torch.arange(4).view(1, 4, 1, 1, 1) * 1000
    row = torch.arange(10).view(1, 1, 10, 1, 1) * 50
    column = torch.arange(40).view(1, 1, 1, 40, 1)
    features = (image + area + row + column).float()
    regions = features.reshape(8, 400, 1)
    actual = _append_representatives(regions, 2, 4, "spatial_avg", height=40, width=40)
    for image_index in range(2):
        expected = torch.stack([
            region[top:top + 5, left:left + 20].mean()
            for region in features[image_index]
            for top in (0, 5)
            for left in (0, 20)
        ])
        for query_area in range(4):
            destination = 4 * image_index + query_area
            torch.testing.assert_close(actual[destination, :400], regions[destination], rtol=0, atol=0)
            torch.testing.assert_close(actual[destination, 400:, 0], expected, rtol=0, atol=0)
    return {"passed": True, "p4_hw": [40, 40], "area_hw": [10, 40], "subarea_hw": [5, 20],
            "tokens_per_subarea": 100, "representatives_per_area": 4, "kv_tokens_per_area": 416,
            "order": "area-major, then top-left / top-right / bottom-left / bottom-right"}


def measure_spatial_attention(model, p4, activate, inputs, image_ids, device, out, torch):
    import csv

    from attention_diagnostics import observe, summarize_attention
    from fixed_area_experiment import write_json

    rows = []
    for feature_path, variants in (("G4", ("avg", "spatial_avg")),
                                   ("AvgPool", ("avg",)), ("SpatialAvgPool", ("spatial_avg",))):
        activate(feature_path)
        print(f"Probing representative weights: {feature_path}", flush=True)
        image_id = None

        def hook_for(layer):
            def hook(module, args):
                for variant in variants:
                    row = observe(module, args[0], image_id, layer, variant)
                    row["feature_path"] = feature_path
                    rows.append(row)
            return hook

        hooks = [module.register_forward_pre_hook(hook_for(layer)) for layer, module in enumerate(p4, 1)]
        try:
            with torch.inference_mode():
                for image_id, batch in zip(image_ids, inputs.split(1)):
                    model(batch.to(device))
        finally:
            for hook in hooks:
                hook.remove()

    if len(rows) != 4 * len(p4) * len(image_ids):
        raise RuntimeError(f"Unexpected attention observation count: {len(rows)}")
    stats = summarize_attention(rows)
    write_json(out / "attention_observations.json", rows)
    write_json(out / "attention_summary.json", stats)
    with (out / "attention_by_module.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats["per_module"][0]))
        writer.writeheader()
        writer.writerows(stats["per_module"])
    return {row["feature_path"]: row for row in stats["pooled_over_equal_sized_images_and_modules"]
            if row["feature_path"] != "G4"}


def main():
    args = parse_args()
    arm_modes = SPATIAL_ARMS if args.experiment == "spatial" else ARMS
    repo = args.repo.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    data_file = args.data.resolve(strict=True)
    annotations = args.annotations.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty Cross-Area output directory: {out}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    from fixed_area_experiment import (
        YOLOV12_COMMIT, attention_modules, batch_tensor, image_paths,
        time_forward, time_inference, verify_checkout, write_json,
    )
    from area_oracle import load_image

    verify_checkout(repo)
    with weights.open("rb") as stream:
        weight_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if weight_sha != WEIGHT_SHA:
        raise ValueError("Checkpoint does not match the YOLOv12-N turbo checkpoint used by G4")

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.nn.modules import block
    from cross_area_attention import install_cross_area, set_pooling

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The pinned author package was not imported")
    block.USE_FLASH_ATTN = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "RTX 3090" not in gpu:
        raise ValueError(f"This pilot requires an RTX 3090, got {gpu}")

    data = check_det_dataset(str(data_file), autodownload=False)
    paths = image_paths([Path(data["val"])], IMG_FORMATS)
    if len(paths) != 100:
        raise ValueError(f"COCO100 must contain 100 images, found {len(paths)}")
    coco = COCO(str(annotations))
    ids = [int(path.stem) for path in paths]
    if len(set(ids)) != 100 or any(coco.imgs[i]["file_name"] != p.name for i, p in zip(ids, paths)):
        raise ValueError("COCO100 image IDs do not match the official annotations")
    if args.experiment == "spatial":
        pilot_bytes = args.pilot_summary.read_bytes()
        pilot = json.loads(pilot_bytes)
        old = pilot["environment"]
        if not (
            pilot["parity"]["passed"] and old["image_ids"] == ids and old["physical_gpu_index"] == args.device
            and old["checkpoint_sha256"] == weight_sha and old["gpu"] == gpu
            and old["batch"] == 1 and old["imgsz"] == SIZE
            and old["precision"] == "FP32 (TF32 disabled)" and not old["flash_attention"]
        ):
            raise ValueError("The spatial comparison must use the verified pilot's COCO100 and GPU settings")

    order = random.Random(42).sample(list(zip(ids, paths)), 100)
    decoded = [load_image(path, (coco.imgs[i]["height"], coco.imgs[i]["width"])) for i, path in order]
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    inputs = batch_tensor([letterbox(image=image) for image in decoded])
    parity_ids = [i for i, _ in order[:20]]

    detector = YOLO(str(weights), task="detect")
    parameter_count = sum(param.numel() for param in detector.model.parameters())
    model = detector.model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
    p4, p5 = attention_modules(model, block.AAttn)
    stock = [module.forward for module in p4]
    geometry = []

    def record_shape(module, positional_inputs):
        _, channels, height, width = positional_inputs[0].shape
        geometry.append({
            "channels": channels, "height": height, "width": width, "areas": module.area,
            "heads": module.num_heads, "head_dim": module.head_dim,
        })

    hooks = [module.register_forward_pre_hook(record_shape) for module in p4]
    with torch.inference_mode():
        model(inputs[0:1].to(device))
    for hook in hooks:
        hook.remove()
    if len(geometry) != 4 or any((row["height"], row["width"]) != (40, 40) for row in geometry):
        raise RuntimeError(f"Unexpected P4 geometry: {geometry}")

    timing_args = SimpleNamespace(warmup=30, samples=100, repeats=1)
    post = dict(conf=0.25, iou=0.7, max_det=300)
    validation_post = {**post, "conf": 0.001}
    metadata = {
        "commit": YOLOV12_COMMIT, "checkpoint": str(weights), "checkpoint_sha256": weight_sha,
        "data": str(data_file), "annotations": str(annotations), "image_ids": ids,
        "gpu": gpu, "physical_gpu_index": args.device, "torch": torch.__version__,
        "python": sys.version.split()[0], "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "-i", args.device, "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "precision": "FP32 (TF32 disabled)", "batch": 1, "imgsz": SIZE,
        "attention_backend": "explicit PyTorch QK, stable softmax and AV", "flash_attention": False,
        "p4": geometry, "p5_areas": [module.area for module in p5],
        "validation_postprocess": validation_post, "end_to_end_postprocess": post,
        "timing": {"seed": 42, "warmup_per_arm_and_scope": 30, "samples_per_repeat": 100,
                   "repeats": 3, "rotating_arm_order": True, "cuda_synchronization": True},
        "parameter_convention": "YOLOv12 model parameters before Conv-BN fusion",
        "flops_convention": (
            "640x640 batch-1 fused forward, PyTorch profiler Conv2d and matrix-multiply FLOPs "
            "(multiply and add count separately) plus arithmetic for AvgPool. Common elementwise, "
            "softmax, and memory operations excluded. MaxPool comparisons reported separately."
        ),
    }
    parity = {"passed": False, "rtol": RTOL, "atol": ATOL, "image_ids": parity_ids, "per_image": []}
    summary = {"environment": metadata, "parity": parity, "arms": []}
    if args.experiment == "spatial":
        metadata["pilot_summary_sha256"] = hashlib.sha256(pilot_bytes).hexdigest()
        summary["spatial_geometry"] = check_spatial_geometry(torch)
        print("Spatial geometry passed: 2x2 of 5x20, 16 representative K/V per image", flush=True)
    write_json(out / "summary.json", summary)
    run_path = out / "parity.json"

    # Compare raw YOLO outputs on one fused model, first with the stock methods
    # and then with the new methods running their no-representative code path.
    try:
        with torch.inference_mode():
            reference = [
                [leaf.cpu() for leaf in forward_tensors(model(batch.to(device)))]
                for batch in inputs[:20].split(1)
            ]
            install_cross_area(p4)
            for image_id, batch, expected in zip(parity_ids, inputs[:20].split(1), reference):
                actual = [leaf.cpu() for leaf in forward_tensors(model(batch.to(device)))]
                if len(expected) != len(actual):
                    raise RuntimeError(f"Changed output structure on image {image_id}")
                error = max(float((got - want).abs().max()) for got, want in zip(actual, expected))
                parity["per_image"].append({"id": image_id, "max_abs_error": error})
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)
        parity["max_abs_error"] = max(sample["max_abs_error"] for sample in parity["per_image"])
        parity["image_count"] = len(parity_ids)
        parity["passed"] = True
    except Exception as error:
        parity["error"] = str(error)
        raise RuntimeError("G4 parity failed. Performance comparison did not run.") from error
    finally:
        write_json(run_path, parity)
        write_json(out / "summary.json", summary)

    print(f"G4 parity passed on {len(parity_ids)} images; max abs error = {parity['max_abs_error']}", flush=True)
    cross = [module.forward for module in p4]
    sample = inputs[0:1].to(device)
    arms = {name: {"name": name, "pooling": pooling, "parameters": parameter_count}
            for name, pooling in arm_modes.items()}

    def activate(name):
        pooling = arm_modes[name]
        set_pooling(p4, pooling)
        for module, forward in zip(p4, stock if pooling == "none" else cross):
            module.forward = forward
        if any(module.area != 4 for module in p4) or any(module.area != 1 for module in p5):
            raise RuntimeError("P4/P5 area settings changed")

    # Verify each arm actually runs and trace the extra QK and AV work.
    for name, arm in arms.items():
        activate(name)
        with torch.inference_mode():
            actual = [leaf.cpu() for leaf in forward_tensors(model(sample))]
        if len(actual) != len(reference[0]) or any(
            got.shape != expected.shape or not torch.isfinite(got).all()
            for got, expected in zip(actual, reference[0])
        ):
            raise RuntimeError(f"{name} returned invalid detector outputs")
        arm["smoke_max_abs_delta_vs_g4"] = max(
            float((got - expected).abs().max()) for got, expected in zip(actual, reference[0])
        )
        flops = profile_flops(model, sample, geometry, arm["pooling"], torch)
        arm.update(flops=flops["total"], flops_detail=flops)
    expected_extra = sum(4 * row["height"] * row["width"] * row["areas"] * row["channels"]
                         for row in geometry)
    for name, pooling in arm_modes.items():
        expected_delta = expected_extra * REPRESENTATIVES_PER_AREA[pooling]
        observed_extra = (arms[name]["flops_detail"]["counted_operators"]["aten::bmm"]
                          - arms["G4"]["flops_detail"]["counted_operators"]["aten::bmm"])
        if observed_extra != expected_delta:
            raise RuntimeError(f"{name}: BMM FLOPs delta {observed_extra} != {expected_delta}")
    metadata["expected_cross_area_bmm_delta"] = expected_extra
    del reference, sample

    # A fixed order of data, with the arm order rotated by repeat.
    predict = dict(device=args.device, imgsz=SIZE, half=False, verbose=False, **post)
    activate("G4")
    detector.predict(inputs[0:1], **predict)
    backend = detector.predictor.model
    if backend.fp16 or backend.device != device or backend.model is not model:
        raise RuntimeError("Predictor did not reuse the fused FP32 model on the selected GPU")

    def predict_end_to_end(image):
        tensor = batch_tensor([letterbox(image=image)])
        return detector.predict(tensor, **predict)[0].boxes.data.detach().cpu()

    for arm in arms.values():
        arm["forward_repeats"], arm["end_to_end_repeats"] = [], []
    names = list(arms)
    for repeat in range(3):
        for name in names[repeat:] + names[:repeat]:
            activate(name)
            print(f"Timing repeat {repeat + 1}/3: {name}", flush=True)
            arms[name]["forward_repeats"].append(time_forward(backend, inputs, timing_args))
            arms[name]["end_to_end_repeats"].append(time_inference(
                predict_end_to_end, decoded, device, timing_args,
                "decoded BGR to CPU detections including letterbox, transfer, forward and NMS",
                "PyTorch CUDA allocated peak including the fused model and inference intermediates",
            ))
    for arm in arms.values():
        arm["forward"] = summarize_timing(arm.pop("forward_repeats"), torch)
        arm["end_to_end"] = summarize_timing(arm.pop("end_to_end_repeats"), torch)

    # Evaluate every image, including images with no predictions. Read the
    # author's predictions in original-image coordinates and COCO category IDs.
    for name, arm in arms.items():
        activate(name)
        print(f"Evaluating COCO100: {name}", flush=True)
        arm_dir = out / name
        metrics, prediction_count, path = evaluate_coco(
            model, data_file, coco, ids, arm_dir, args.device, validation_post,
        )
        arm["metrics"] = metrics
        arm["prediction_count"] = prediction_count
        arm["predictions"] = str(path.relative_to(out))
        write_json(arm_dir / "result.json", arm)
        summary["arms"].append(arm)
        write_json(out / "summary.json", summary)
        print(f"{name}: {arm['metrics']}", flush=True)

    if args.experiment == "spatial":
        prior_arms = {arm["name"]: arm for arm in pilot["arms"]}
        for name in ("G4", "AvgPool"):
            old_predictions = (args.pilot_summary.parent / prior_arms[name]["predictions"]).read_bytes()
            current_predictions = (out / arms[name]["predictions"]).read_bytes()
            if json.loads(current_predictions) != json.loads(old_predictions):
                raise RuntimeError(f"{name} did not reproduce the original pilot predictions")
        summary["pilot_predictions_reproduced"] = ["G4", "AvgPool"]
        attention = measure_spatial_attention(model, p4, activate, inputs, [i for i, _ in order], device, out, torch)
        for name, arm in arms.items():
            arm["attention"] = attention.get(name)
            write_json(out / name / "result.json", arm)
        write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
