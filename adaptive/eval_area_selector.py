"""Evaluate a frozen YOLOv12 detector with one learned P4 route per image."""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, pstdev

from area_oracle import coco_metrics
from fixed_area_experiment import (
    YOLOV12_COMMIT,
    attention_modules,
    batch_tensor,
    image_paths,
    time_forward,
    time_inference,
    verify_checkout,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help=f"Author checkout at {YOLOV12_COMMIT}")
    parser.add_argument("--weights", type=Path, required=True, help="Local author turbo .pt checkpoint")
    parser.add_argument("--selector", type=Path, required=True, help="Selector .pt from train_area_selector.py")
    parser.add_argument("--data", type=Path, required=True, help="Local COCO val2017 YAML")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--device", default="0", help="Single CUDA device index or cpu")
    parser.add_argument("--half", action="store_true", help="Use the FP16 detector with FP32 selector")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="Fixed-run seed for ranking demo and timing inputs")
    parser.add_argument("--demo-images", type=int, default=3)
    parser.add_argument("--benchmark", action="store_true", help="Measure batch-1 forward and end-to-end latency")
    parser.add_argument("--timing-images", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=100, help="Measurements per timing scope and repeat")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fixed-run", type=Path, help="Fixed full-val output for 5 offline ratio-matched shuffles")
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be cpu or a single numeric CUDA device index")
    if args.half and args.device == "cpu":
        parser.error("--half requires CUDA")
    if min(args.workers, args.warmup) < 0 or min(args.demo_images, args.timing_images, args.samples, args.repeats) < 1:
        parser.error("image/sample/repeat counts must be positive and workers/warmup cannot be negative")
    return args


class AreaRouter:
    def __init__(self, model, p4, p5, checkpoint, device):
        from train_area_selector import P4_LAYER, make_selector, pool_p4_feature

        self.p4 = p4
        self.p5 = p5
        self.areas = checkpoint["areas"]
        self.mean = checkpoint["feature_mean"].to(device=device)
        self.std = checkpoint["feature_std"].to(device=device)
        self.selector = make_selector(self.mean.numel(), len(self.areas))
        self.selector.load_state_dict(checkpoint["state_dict"])
        self.selector.to(device=device).eval().requires_grad_(False)
        self.pool_feature = pool_p4_feature
        self.calls = 0
        self.last_area = None
        self.audited_modules = set(p4 + p5)
        self.seen_modules = set()
        self.audit_handles = []
        self.handle = model.model[P4_LAYER].register_forward_pre_hook(self.route)

    def route(self, _, inputs):
        feature_map = inputs[0]
        if feature_map.shape[0] != 1:
            raise RuntimeError("The learned router requires batch size 1")
        channels = self.pool_feature(feature_map)
        if channels.shape != (1, self.mean.numel()):
            raise RuntimeError(f"Unexpected P4 selector feature shape: {tuple(channels.shape)}")
        logits = self.selector((channels - self.mean) / self.std)
        chosen = self.areas[int(logits.argmax(dim=1).item())]
        if feature_map.shape[-2] * feature_map.shape[-1] % chosen:
            raise RuntimeError(f"P4 tokens cannot be split into {chosen} areas")
        for module in self.p4:
            module.area = chosen
        self.calls += 1
        self.last_area = chosen
        if self.audit_handles:
            self.seen_modules.clear()

    def start_audit(self):
        self.audit_handles = [
            module.register_forward_pre_hook(self.observe_attention) for module in self.p4 + self.p5
        ]

    def stop_audit(self):
        for handle in self.audit_handles:
            handle.remove()
        self.audit_handles.clear()

    def observe_attention(self, module, _):
        expected = self.last_area if module in self.p4 else 1
        if module.area != expected or module in self.seen_modules:
            raise RuntimeError("A P4/P5 attention module used an unexpected area or executed more than once")
        self.seen_modules.add(module)

    def checked_choice(self, previous_calls):
        if self.calls != previous_calls + 1 or self.seen_modules != self.audited_modules:
            raise RuntimeError("Expected one router and one execution of each P4/P5 attention module")
        return self.last_area


def read_selector(path, half):
    import torch
    from train_area_selector import FEATURE_COUNT, IMAGE_SIZE, P4_LAYER, POOL_GRID

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["commit"] != YOLOV12_COMMIT:
        raise ValueError("The selector checkpoint was trained with a different YOLOv12 revision")
    if tuple(checkpoint["pool_grid"]) != POOL_GRID or checkpoint["p4_layer"] != P4_LAYER or checkpoint["imgsz"] != IMAGE_SIZE:
        raise ValueError("Expected selector trained with P4 layer 6, 2x2 pooling and 640x640 inputs")
    if checkpoint["forward_half"] != half:
        raise ValueError("Use the same detector precision as the selector training, controlled by --half")
    areas = checkpoint["areas"]
    if not areas or len(set(areas)) != len(areas) or any(type(area) is not int or area < 1 or 1600 % area for area in areas):
        raise ValueError("Selector areas must be distinct positive integers that divide 1,600 P4 tokens")
    mean, std = checkpoint["feature_mean"], checkpoint["feature_std"]
    if mean.shape != (FEATURE_COUNT,) or std.shape != mean.shape or mean.dtype != torch.float32 or std.dtype != mean.dtype:
        raise ValueError("Expected two float32 selector normalization vectors of length 512")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Selector normalization has non-finite or nonpositive values")
    return checkpoint


def evaluate_shuffles(fixed_run, summary, coco, choices):
    fixed = json.loads((fixed_run / "summary.json").read_text(encoding="utf-8"))
    for key in ("commit", "checkpoint_sha256", "imgsz", "data", "requested_precision", "thresholds"):
        if fixed[key] != summary[key]:
            raise ValueError(f"Fixed run used a different {key}; cannot compare shuffled routes")
    images = [record["image_id"] for record in choices]
    routes = [record["area"] for record in choices]
    counts = Counter(routes)
    image_ids = set(images)
    arms = {arm["p4_area"]: arm["validation"] for arm in fixed["arms"] if "validation" in arm}
    predictions = {}
    for area in counts:
        arm = arms[area]
        if not arm["coco_category_ids"] or arm["images"] != len(images):
            raise ValueError(f"G{area} does not use the same held-out COCO image count")
        grouped = defaultdict(list)
        elements = json.loads((fixed_run / arm["predictions"]).read_text(encoding="utf-8"))
        for prediction in elements:
            image_id = prediction["image_id"]
            if image_id not in image_ids or prediction["category_id"] not in coco.cats:
                raise ValueError(f"G{area} predictions do not match official validation IDs")
            grouped[image_id].append(prediction)
        predictions[area] = grouped

    evaluated = {}

    def measure(assignment):
        assignment = tuple(assignment)
        if assignment not in evaluated:
            selected_predictions = [
                prediction for image_id, area in zip(images, assignment)
                for prediction in predictions[area].get(image_id, ())
            ]
            evaluated[assignment] = coco_metrics(coco, images, selected_predictions)
        return evaluated[assignment]

    actual_assignment = measure(routes)
    trials = []
    for seed in (0, 1, 2, 3, 4):
        shuffled = routes.copy()
        random.Random(seed).shuffle(shuffled)
        if Counter(shuffled) != counts:
            raise AssertionError("Shuffled route counts changed")
        trials.append({"seed": seed, "coco": measure(shuffled)})
    values = [trial["coco"]["mAP50-95"] for trial in trials]
    return {
        "fixed_run": str(fixed_run),
        "area_counts": dict(counts),
        "learned_assignment_from_fixed_cache": actual_assignment,
        "trials": trials,
        "mAP50-95_mean": fmean(values),
        "mAP50-95_stdev": pstdev(values),
    }


def main():
    args = parse_args()
    repo = args.repo.resolve()
    weights = args.weights.resolve(strict=True)
    selector_path = args.selector.resolve(strict=True)
    data_path = args.data.resolve(strict=True)
    out = args.out.resolve()
    if weights.suffix.lower() != ".pt" or not weights.is_file() or not selector_path.is_file():
        raise ValueError("Pass local detector and selector checkpoints")
    verify_checkout(repo)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty output directory: {out}")
    sys.path.insert(0, str(repo))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if args.device == "cpu" else args.device

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.modules.block import AAttn, USE_FLASH_ATTN
    from ultralytics.utils.patches import imread

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The author checkout was not imported")

    checkpoint = read_selector(selector_path, args.half)
    with weights.open("rb") as file:
        weight_sha = hashlib.file_digest(file, "sha256").hexdigest()
    if checkpoint["base_checkpoint_sha256"] != weight_sha:
        raise ValueError("Detector checkpoint differs from the selector training provenance")

    imgsz = checkpoint["imgsz"]
    detector = YOLO(str(weights), task="detect")
    detector.model.eval().requires_grad_(False)
    p4, p5 = attention_modules(detector.model, AAttn)
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    router = AreaRouter(detector.model, p4, p5, checkpoint, device)
    postprocess = {"conf": 0.25, "iou": 0.7, "max_det": 300}
    validation_postprocess = {**postprocess, "conf": 0.001}
    predict_args = dict(device=args.device, imgsz=imgsz, half=args.half, verbose=False, **postprocess)
    resize = LetterBox(new_shape=(imgsz, imgsz), auto=False)

    data = check_det_dataset(str(data_path), autodownload=False)
    validation_list = data["val"]
    if not isinstance(validation_list, str) or "coco" not in validation_list or not validation_list.endswith(f"{os.sep}val2017.txt"):
        raise ValueError("Expected a COCO val2017.txt manifest recognized by the author's evaluator")
    annotation_path = Path(data["path"]) / "annotations" / "instances_val2017.json"
    coco = COCO(str(annotation_path))
    paths = image_paths([Path(validation_list)], IMG_FORMATS)
    selected = random.Random(args.seed).sample(paths, min(max(20, args.demo_images), len(paths)))[:args.demo_images]
    sorted_timing = []
    if args.benchmark:
        timing_count = min(args.timing_images, args.samples, len(paths))
        sorted_timing = random.Random(args.seed).sample(paths, timing_count)

    decoded = {}
    for path in dict.fromkeys([*selected, *sorted_timing]):
        image = imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        decoded[path] = image

    def predict_end_to_end(image):
        tensor = batch_tensor([resize(image=image)])
        return detector.predict(tensor, **predict_args)[0].boxes.data.detach().cpu()

    # Initialize the backend before counting forward calls and measuring latency.
    predict_end_to_end(decoded[selected[0]])
    backend = detector.predictor.model
    if backend.fp16 != args.half or backend.device != device or backend.model is not detector.model:
        raise RuntimeError("Prediction backend does not expose the same frozen detector and precision")

    demo_dir = out / "demo"
    demo_dir.mkdir()
    demos = []
    choices = []

    class RoutedValidator(DetectionValidator):
        def preprocess(self, batch):
            self.previous_calls = router.calls
            return super().preprocess(batch)

        def update_metrics(self, preds, batch):
            path, = batch["im_file"]
            image_id = int(Path(path).stem)
            choices.append({
                "image_id": image_id,
                "path": str(path),
                "area": router.checked_choice(self.previous_calls),
            })
            super().update_metrics(preds, batch)

    try:
        router.start_audit()
        try:
            for index, path in enumerate(selected, 1):
                previous_calls = router.calls
                bgr = resize(image=decoded[path])
                prediction = detector.predict(batch_tensor([bgr]), **predict_args)[0]
                area = router.checked_choice(previous_calls)
                filename = demo_dir / f"{index:02}-{path.stem}-L{area}.jpg"
                prediction.save(filename=str(filename), img=bgr)
                if not filename.is_file():
                    raise RuntimeError(f"Demo image was not written: {filename}")
                demos.append({
                    "source": str(path), "result": str(filename.relative_to(out)),
                    "area": area, "boxes": prediction.boxes.data.detach().cpu().tolist(),
                })
        finally:
            router.stop_audit()

        summary = {
            "commit": YOLOV12_COMMIT,
            "checkpoint": str(weights),
            "checkpoint_sha256": weight_sha,
            "selector": str(selector_path),
            "device": str(device),
            "device_selection": args.device,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "requested_precision": "fp16" if args.half else "fp32",
            "attention_backend": "flash_attn_func (FP16)" if device.type == "cuda" and USE_FLASH_ATTN else "explicit PyTorch attention",
            "imgsz": imgsz,
            "data": str(data_path),
            "thresholds": {"demo_and_end_to_end": postprocess, "validation": validation_postprocess},
            "areas": router.areas,
            "p4_attention_modules": len(p4),
            "p5_area": 1,
            "p5_attention_modules": len(p5),
            "demo": demos,
        }
        if args.benchmark:
            timing_images = [decoded[path] for path in sorted_timing]
            inputs = batch_tensor([resize(image=image) for image in timing_images])
            summary["timing_pool"] = [str(path) for path in sorted_timing]
            summary["timing_settings"] = {"warmup": args.warmup, "samples": args.samples, "repeats": args.repeats}
            summary["timing"] = time_forward(backend, inputs, args)
            summary["end_to_end_timing"] = time_inference(
                predict_end_to_end, timing_images, device, args,
                "batch 1, decoded BGR to CPU boxes, including square letterbox, preprocessing, transfers, forward and NMS; excludes file I/O and rendering",
                "PyTorch CUDA allocated memory for model and one full prediction including transfers, forward and NMS; increment relative to post-warmup allocation",
            )
            summary["end_to_end_timing"]["postprocess"] = postprocess
        write_json(out / "summary.json", summary)

        router.start_audit()
        try:
            validator = RoutedValidator(
                save_dir=out / "val",
                args=dict(
                    task="detect", mode="val", data=str(data_path), split="val", rect=False, cache=False,
                    imgsz=imgsz, batch=1, device=args.device, half=args.half, workers=args.workers,
                    save_json=True, plots=False, **validation_postprocess,
                ),
            )
            scores = validator(model=detector.model)
        finally:
            router.stop_audit()
    finally:
        router.handle.remove()

    expected_ids = {int(path.stem) for path in paths}
    actual_ids = {record["image_id"] for record in choices}
    if not validator.is_coco or actual_ids != expected_ids or len(choices) != len(expected_ids):
        raise RuntimeError("Validation choices do not match the selected COCO image list")
    if int(validator.nt_per_class.sum()) == 0:
        raise RuntimeError("Validation found zero ground-truth labels")
    predictions_path = validator.save_dir / "predictions.json"
    if not predictions_path.is_file():
        write_json(predictions_path, [])
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    metrics = coco_metrics(coco, sorted(actual_ids), predictions)
    summary["validation"] = {
        "images": len(choices),
        "labels": int(validator.nt_per_class.sum()),
        "area_counts": {area: sum(record["area"] == area for record in choices) for area in router.areas},
        "coco": metrics,
        "metrics": {key: float(value) for key, value in scores.items()},
        "native_metrics": {key: float(value) for key, value in validator.metrics.results_dict.items()},
        "speed_ms_per_image": dict(validator.speed),
        "predictions": str(predictions_path.relative_to(out)),
        "choices": "choices.json",
        "audited_single_route": True,
    }
    write_json(out / "choices.json", choices)
    write_json(out / "summary.json", summary)
    print(f"Validated {len(choices)} learned routes: COCO AP {metrics['mAP50-95']}", flush=True)
    if args.fixed_run:
        summary["offline_shuffle"] = evaluate_shuffles(args.fixed_run.resolve(strict=True), summary, coco, choices)
        write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
