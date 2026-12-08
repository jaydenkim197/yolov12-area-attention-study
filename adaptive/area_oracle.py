"""Evaluate ground-truth-assisted P4 routing offline on a labeled development split."""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from fixed_area_experiment import (
    YOLOV12_COMMIT,
    attention_modules,
    batch_tensor,
    time_inference,
    verify_checkout,
    write_json,
)


AREAS = (1, 2, 4, 5, 8, 10, 16, 20)
METRICS = ("mAP50-95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Author checkout at " + YOLOV12_COMMIT)
    parser.add_argument("--weights", type=Path, required=True, help="Local author YOLOv12-N turbo .pt file")
    parser.add_argument("--manifest", type=Path, required=True, help="Development image manifest with id, file_name and path")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instances annotations covering the manifest")
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--device", default="0", help="Single CUDA device index or cpu")
    parser.add_argument("--half", action="store_true", help="Use FP16 forward on CUDA; compute detection loss in FP32")
    parser.add_argument("--seed", type=int, default=42, help="Seed for shared timing inputs and matched random routing")
    parser.add_argument("--timing-images", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0, 2.0],
                        help="Nonnegative latency weights after normalizing loss and time to the G4 baseline")
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be cpu or a single numeric CUDA device index")
    if args.half and args.device == "cpu":
        parser.error("--half requires CUDA")
    if min(args.samples, args.repeats, args.timing_images, args.warmup) < 1:
        parser.error("timing counts must be positive")
    if any(not math.isfinite(value) or value < 0 for value in args.lambdas):
        parser.error("--lambdas must contain finite, nonnegative values")
    return args


def read_manifest(path, coco):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("The manifest must be a nonempty JSON list")
    images = {}
    for row in rows:
        image_id = row["id"]
        file_name = row["file_name"]
        if type(image_id) is not int or image_id in images or image_id not in coco.imgs:
            raise ValueError(f"Unexpected or duplicate COCO image ID {image_id!r}")
        if file_name != coco.imgs[image_id]["file_name"] or file_name != f"{image_id:012d}.jpg":
            raise ValueError(f"Manifest file_name does not match COCO image ID {image_id}")
        image_path = (path.parent / row["path"]).resolve(strict=True)
        if not image_path.is_file():
            raise ValueError(f"Not an image file: {image_path}")
        images[image_id] = image_path
    return dict(sorted(images.items()))


def load_image(path, original_shape):
    import cv2
    from ultralytics.utils.patches import imread

    image = imread(str(path))
    if image is not None and image.shape[:2] != original_shape:
        image = imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != original_shape:
        raise ValueError(f"Decoded image dimensions do not match COCO annotations: {path}")
    return image


def prepare_batch(image, annotations, category_index, resize, device, dtype):
    import numpy as np
    import torch
    from ultralytics.utils.instance import Instances

    height, width = image.shape[:2]
    size = 640
    boxes = []
    classes = []
    for annotation in annotations:
        if annotation.get("iscrowd", 0):
            continue
        x, y, box_width, box_height = annotation["bbox"]
        if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
            raise ValueError(f"Non-finite ground-truth box for image ID {annotation['image_id']}")
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + box_width), min(height, y + box_height)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
            classes.append(category_index[annotation["category_id"]])

    instances = Instances(
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        segments=np.empty((0, 0, 2), dtype=np.float32),
        bbox_format="xyxy",
        normalized=False,
    )
    gain = min(size / height, size / width)
    transformed = resize({"img": image, "instances": instances, "ratio_pad": (gain, gain)})
    instances = transformed["instances"]
    instances.convert_bbox("xywh")
    instances.normalize(size, size)
    tensors = {
        "img": batch_tensor([transformed["img"]]).to(device=device, dtype=dtype),
        "batch_idx": torch.zeros(len(classes), device=device, dtype=torch.float32),
        "cls": torch.tensor(classes, device=device, dtype=torch.float32),
        "bboxes": torch.as_tensor(instances.bboxes, device=device, dtype=torch.float32),
    }
    return tensors, transformed["ratio_pad"]


def coco_metrics(coco, images, predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        if predictions:
            detections = coco.loadRes([record.copy() for record in predictions])
        else:
            detections = COCO()
            detections.dataset = {
                "images": [coco.imgs[image_id] for image_id in images],
                "categories": list(coco.cats.values()),
                "annotations": [],
            }
            detections.createIndex()
        evaluation = COCOeval(coco, detections, "bbox")
        evaluation.params.imgIds = list(images)
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return {metric: float(value) if value >= 0 else None for metric, value in zip(METRICS, evaluation.stats)}


def evaluate_routes(coco, images, predictions, arms, lambdas, seed):
    image_ids = list(images)
    losses = {area: arms[area]["image_losses"] for area in AREAS}
    latency = {area: arms[area]["forward"]["p50_ms"] for area in AREAS}
    reference_loss = fmean(losses[4][image_id]["total"] for image_id in image_ids)
    if reference_loss <= 0 or latency[4] <= 0:
        raise ValueError("G4 must have positive mean loss and timing to normalize the routing objective")
    assignments = []
    cached_metrics = {
        (area,) * len(image_ids): arms[area]["coco"] for area in AREAS
    }

    def measure(routes):
        routes = tuple(routes)
        if routes not in cached_metrics:
            chosen = [
                prediction
                for image_id, area in zip(image_ids, routes)
                for prediction in predictions[area].get(image_id, ())
            ]
            cached_metrics[routes] = coco_metrics(coco, images, chosen)
        counts = Counter(routes)
        return {
            "coco": cached_metrics[routes],
            "area_counts": {area: counts[area] for area in AREAS},
            "mean_native_loss": fmean(losses[area][image_id]["total"] for image_id, area in zip(image_ids, routes)),
            "estimated_forward_ms": fmean(latency[area] for area in routes),
        }

    for weight in dict.fromkeys(lambdas):
        loss_weight = 1 / max(1, weight)
        latency_weight = weight * loss_weight
        selected = [
            min(AREAS, key=lambda area: (
                loss_weight * (losses[area][image_id]["total"] / reference_loss)
                + latency_weight * (latency[area] / latency[4]),
                latency[area],
                area,
            ))
            for image_id in image_ids
        ]
        oracle = measure(selected)
        comparison_areas = [area for area in AREAS if latency[area] <= oracle["estimated_forward_ms"] + 1e-9]
        best_fixed = max(comparison_areas, key=lambda area: (arms[area]["coco"]["mAP50-95"], -latency[area], -area))
        shuffled = selected.copy()
        random.Random(seed).shuffle(shuffled)
        assignments.append({
            "lambda": weight,
            "oracle": oracle,
            "selected_area_by_image_id": dict(zip(image_ids, selected)),
            "best_fixed_at_or_below_estimated_forward_budget": {
                "area": best_fixed,
                **measure([best_fixed] * len(image_ids)),
                "forward_budget_slack_ms": oracle["estimated_forward_ms"] - latency[best_fixed],
            },
            "ratio_matched_random": measure(shuffled),
        })
    return {
        "loss_normalizer_g4_mean": reference_loss,
        "latency_normalizer_g4_p50_ms": latency[4],
        "objective": "native image loss / G4 mean native loss + lambda * arm forward p50 / G4 forward p50",
        "assignments": assignments,
    }


def main():
    args = parse_args()
    repo = args.repo.resolve()
    weights = args.weights.resolve(strict=True)
    out = args.out.resolve()
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError("--weights must be a local .pt file")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty output directory: {out}")
    verify_checkout(repo)
    sys.path.insert(0, str(repo))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if args.device == "cpu" else args.device

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.modules.block import AAttn, USE_FLASH_ATTN
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils import ops

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The author checkout was not imported")
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = torch.float16 if args.half else torch.float32
    coco = COCO(str(args.annotations.resolve(strict=True)))
    images = read_manifest(args.manifest.resolve(strict=True), coco)
    if not any(coco.imgToAnns[image_id] for image_id in images):
        raise ValueError("The development manifest contains no annotated images")
    categories = coco80_to_coco91_class()
    if sorted(coco.cats) != categories:
        raise ValueError("Expected the 80 official COCO detection categories")
    category_index = {category: index for index, category in enumerate(categories)}
    resize = LetterBox(new_shape=(640, 640), auto=False)
    # Preserve all checkpoint training args. The public YOLO wrapper prunes them.
    native_model, _ = attempt_load_one_weight(str(weights), device=device)
    if native_model.yaml.get("scale") not in (None, "", "n") or native_model.model[-1].nc != len(categories):
        raise ValueError("Expected the author's 80-class YOLOv12-N checkpoint")
    if getattr(native_model, "end2end", False):
        raise ValueError("Expected the author's original non-end-to-end detection head")
    parameter_count = sum(parameter.numel() for parameter in native_model.parameters())
    p4, p5 = attention_modules(native_model, AAttn)
    native_model.fuse(verbose=False).to(device=device, dtype=dtype).eval().requires_grad_(False)
    original_args = native_model.args
    try:
        native_model.args = SimpleNamespace(**original_args)
        criterion = native_model.init_criterion()
    finally:
        native_model.args = original_args
    validator = DetectionValidator(
        save_dir=out,
        args={"task": "detect", "mode": "val", "conf": 0.001, "iou": 0.7, "max_det": 300, "plots": False},
    )
    validator.class_map = categories
    timing_ids = random.Random(args.seed).sample(list(images), min(args.timing_images, args.samples, len(images)))
    image_shapes = {image_id: (coco.imgs[image_id]["height"], coco.imgs[image_id]["width"]) for image_id in images}
    timing_images = [resize(image=load_image(images[image_id], image_shapes[image_id])) for image_id in timing_ids]
    timing_inputs = batch_tensor(timing_images).to(dtype=dtype).split(1)
    del timing_images
    prepare_timing = None
    if device.type == "cuda":
        active_timing_input = torch.empty_like(timing_inputs[0], device=device)

        def prepare_timing(batch):
            active_timing_input.copy_(batch, non_blocking=True)
            torch.cuda.synchronize(device)
            return active_timing_input
    arms = {}
    predictions = {}

    with torch.inference_mode():
        for area in AREAS:
            print(f"Development G{area} on {len(images)} images", flush=True)
            for module in p4:
                module.area = area
            if any(module.area != 1 for module in p5):
                raise RuntimeError("P5 area changed during the Oracle experiment")
            timing = time_inference(
                native_model, timing_inputs, device, args,
                "synchronized batch-1 forward wall time after input transfer; excludes loss, NMS and routing",
                "PyTorch CUDA allocated memory for model, one prepared input and forward intermediates",
                prepare=prepare_timing,
            )
            validator.jdict = []
            losses = {}
            for image_id, path in images.items():
                original_shape = image_shapes[image_id]
                image = load_image(path, original_shape)
                batch, ratio_pad = prepare_batch(image, coco.imgToAnns[image_id], category_index, resize, device, dtype)
                raw = native_model(batch["img"])
                # The Detect head returns (decoded detections, pre-NMS feature maps) in eval mode.
                if not isinstance(raw, tuple) or len(raw) != 2 or not isinstance(raw[1], list):
                    raise RuntimeError("The pinned detector did not return raw feature maps for native detection loss")
                total, components = criterion([feature.float() for feature in raw[1]], batch)
                loss = [float(value) for value in torch.cat((total.reshape(1), components)).cpu().tolist()]
                if not all(math.isfinite(value) for value in loss):
                    raise RuntimeError(f"Non-finite native loss on image {image_id} with G{area}")
                losses[image_id] = dict(zip(("total", "box", "cls", "dfl"), loss))
                nms = validator.postprocess(raw[0].float())[0]
                ops.scale_boxes((640, 640), nms[:, :4], original_shape, ratio_pad=ratio_pad)
                validator.pred_to_json(nms, coco.imgs[image_id]["file_name"])
            grouped = defaultdict(list)
            for record in validator.jdict:
                grouped[record["image_id"]].append(record)
            predictions[area] = grouped
            arms[area] = {
                "p4_area": area,
                "p5_area": 1,
                "forward": timing,
                "image_losses": losses,
                "coco": coco_metrics(coco, images, validator.jdict),
            }
            arm_dir = out / f"G{area}"
            arm_dir.mkdir()
            write_json(arm_dir / "predictions.json", validator.jdict)
            write_json(arm_dir / "result.json", arms[area])

    with weights.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    evaluation = evaluate_routes(coco, images, predictions, arms, args.lambdas, args.seed)
    write_json(out / "summary.json", {
        "scope": "Offline COCO development split, ground-truth-assisted analysis; no trained selector",
        "manifest": str(args.manifest.resolve()),
        "annotations": str(args.annotations.resolve()),
        "image_ids": list(images),
        "commit": YOLOV12_COMMIT,
        "checkpoint": str(weights),
        "checkpoint_sha256": checkpoint_hash,
        "parameters_before_fusing": parameter_count,
        "input": {"shape": [640, 640], "batch": 1, "letterbox": True},
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "forward_precision": str(dtype),
        "attention_backend": "flash_attn_func" if device.type == "cuda" and USE_FLASH_ATTN else "explicit PyTorch attention",
        "loss": {"criterion": type(criterion).__name__, "precision": "float32",
                 "gains": {key: original_args[key] for key in ("box", "cls", "dfl")}, "includes_crowd": False},
        "timing": {
            "seed": args.seed, "warmup": args.warmup, "samples": args.samples,
            "repeats": args.repeats, "image_ids": timing_ids,
            "explanation": "Fixed-arm timings measured. Oracle/random estimates average routed arm p50 values."
                           " These omit all routing overhead and are not measured adaptive latency.",
        },
        "fixed_arms": {
            area: {"coco": arms[area]["coco"], "measured_forward_p50_ms": arms[area]["forward"]["p50_ms"],
                   "result": f"G{area}/result.json", "predictions": f"G{area}/predictions.json"}
            for area in AREAS
        },
        "offline_routing": evaluation,
    })
    print(f"Saved development-only Oracle evidence to {out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
