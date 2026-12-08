"""Compare fixed P4 area counts with the authors' YOLOv12 detector and validator."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from time import perf_counter


YOLOV12_COMMIT = "64d5ffc6db35a1bde446689ab8450ecd43475e00"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Author checkout at " + YOLOV12_COMMIT)
    parser.add_argument("--weights", type=Path, required=True, help="Local author turbo .pt checkpoint")
    parser.add_argument("--data", type=Path, help="Local YOLO validation YAML. Omit for image-only use.")
    parser.add_argument("--source", type=Path, help="Image, directory, or image-list file. Defaults to the YAML's val split.")
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--areas", type=int, nargs="+", default=[2, 4, 8], help="P4 area counts. Baseline 4 is always run.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size, a positive multiple of 32")
    parser.add_argument("--device", default="0", help="Single GPU index or cpu")
    parser.add_argument("--half", action="store_true", help="Use FP16 instead of FP32 on CUDA")
    parser.add_argument("--workers", type=int, default=0, help="Validation dataloader workers")
    parser.add_argument("--seed", type=int, default=0, help="Seed for shared parity, demo, and timing image selection")
    parser.add_argument("--parity-images", type=int, default=20)
    parser.add_argument("--demo-images", type=int, default=3)
    parser.add_argument("--benchmark", action="store_true", help="Also measure batch-1 forward and end-to-end latency")
    parser.add_argument("--timing-images", type=int, default=100, help="Maximum distinct source images for timing")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--samples", type=int, default=200, help="Measurements per repeat and timing scope")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.source is None and args.data is None:
        parser.error("pass --source or --data")
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")
    tokens = (args.imgsz // 16) ** 2
    if any(area < 1 or tokens % area for area in args.areas):
        parser.error(f"every P4 area count must divide {tokens} tokens")
    if min(args.parity_images, args.demo_images, args.timing_images, args.samples, args.repeats) < 1 or min(args.workers, args.warmup) < 0:
        parser.error("image/sample/repeat counts must be positive and workers/warmup cannot be negative")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be cpu or a single numeric CUDA device index")
    if args.half and args.device == "cpu":
        parser.error("--half requires CUDA")
    return args


def verify_checkout(repo):
    if not (repo / "ultralytics" / "__init__.py").is_file():
        raise ValueError(f"Could not find the author's ultralytics package under {repo}")
    git = ["git", "-C", str(repo)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if commit != YOLOV12_COMMIT:
        raise ValueError(f"Expected author commit {YOLOV12_COMMIT}, found {commit}")
    if subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "ultralytics"], check=False).returncode:
        raise ValueError("The author checkout has tracked changes in ultralytics")


def image_paths(sources, formats):
    paths = []
    for source in sources:
        if source.is_dir():
            paths.extend(path for path in source.rglob("*") if path.suffix[1:].lower() in formats and path.is_file())
        elif source.suffix.lower() == ".txt":
            paths.extend(source.parent / line for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        else:
            paths.append(source)
    paths = sorted({path.resolve() for path in paths})
    if not paths:
        raise ValueError("No input images were found")
    for path in paths:
        if not path.is_file() or path.suffix[1:].lower() not in formats:
            raise ValueError(f"Input is not a supported existing image: {path}")
    return paths


def attention_modules(nn_model, attention_class):
    layers = nn_model.model
    p4 = [module for module in layers[6].modules() if isinstance(module, attention_class)]
    p5 = [module for module in layers[8].modules() if isinstance(module, attention_class)]
    if not p4 or not p5 or any(module.area != 4 for module in p4) or any(module.area != 1 for module in p5):
        raise ValueError("The checkpoint must have area-4 AAttn in backbone layer 6 and area-1 AAttn in layer 8")
    if any(not hasattr(module, "qk") or not hasattr(module, "v") for module in p4 + p5):
        raise ValueError("Use the author's turbo checkpoint with separate qk/v projections")
    return p4, p5


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def batch_tensor(images):
    import numpy as np
    import torch

    rgb_batch = np.ascontiguousarray(np.stack(images)[..., ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(rgb_batch).float().div_(255)


def time_inference(run, inputs, device, args, scope, memory_scope, prepare=None):
    import torch

    prepare = prepare or (lambda image: image)
    is_cuda = device.type == "cuda"
    samples = []
    repeat_stats = []

    def summarize(values):
        quantiles = torch.tensor(values).quantile(torch.tensor([0.50, 0.95])).tolist()
        return {"mean_ms": fmean(values), "p50_ms": quantiles[0], "p95_ms": quantiles[1]}

    with torch.inference_mode():
        for index in range(args.warmup):
            run(prepare(inputs[index % len(inputs)]))
        if is_cuda:
            torch.cuda.synchronize(device)
            initial_memory = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(args.repeats):
            current = []
            for sample in range(args.samples):
                image = prepare(inputs[sample % len(inputs)])
                started = perf_counter()
                run(image)
                if is_cuda:
                    torch.cuda.synchronize(device)
                current.append((perf_counter() - started) * 1000)
            repeat_stats.append(summarize(current))
            samples.extend(current)
    result = {
        **summarize(samples),
        "latencies_ms": samples,
        "per_repeat": repeat_stats,
        "scope": scope,
        "memory_scope": memory_scope,
        "distinct_images": min(len(inputs), args.samples),
        "gpu_peak_allocated_mib": None,
        "gpu_peak_increment_mib": None,
    }
    if is_cuda:
        peak = torch.cuda.max_memory_allocated(device)
        result["gpu_peak_allocated_mib"] = peak / 2**20
        result["gpu_peak_increment_mib"] = (peak - initial_memory) / 2**20
    return result


def time_forward(backend, inputs, args):
    import torch

    device = backend.device
    dtype = torch.float16 if backend.fp16 else torch.float32
    batches = inputs.to(device="cpu", dtype=dtype).split(1)
    prepare = None
    if device.type == "cuda":
        active_batch = torch.empty_like(batches[0], device=device)

        def prepare(batch):
            active_batch.copy_(batch, non_blocking=True)
            torch.cuda.synchronize(device)
            return active_batch

    return time_inference(
        backend, batches, device, args,
        "synchronous forward wall time, batch 1, input transfer completed before timer starts",
        "PyTorch CUDA allocated memory for model, one prepared input and forward intermediates; increment relative to post-warmup allocation",
        prepare=prepare,
    )


def main():
    args = parse_args()
    repo = args.repo.resolve()
    weights = args.weights.resolve()
    out = args.out.resolve()
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError("--weights must be a local .pt checkpoint")
    if args.data is not None and (args.data.suffix.lower() not in {".yaml", ".yml"} or not args.data.is_file()):
        raise ValueError("--data must be a local .yaml or .yml file")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty output directory: {out}")
    verify_checkout(repo)
    sys.path.insert(0, str(repo))
    # The author's Attention module checks CUDA capability during import.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if args.device == "cpu" else args.device

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.nn.modules.block import AAttn, USE_FLASH_ATTN
    from ultralytics.utils.patches import imread

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The author checkout was not imported")

    data = check_det_dataset(str(args.data.resolve()), autodownload=False) if args.data else None
    sources = [args.source]
    if args.source is None:
        validation_paths = data["val"]
        sources = [Path(path) for path in ([validation_paths] if isinstance(validation_paths, str) else validation_paths)]
    paths = image_paths(sources, IMG_FORMATS)
    rng = random.Random(args.seed)
    selected = rng.sample(paths, min(max(args.parity_images, args.demo_images), len(paths)))
    timing_paths = []
    if args.benchmark:
        timing_count = min(args.timing_images, args.samples, len(paths))
        timing_paths = random.Random(args.seed).sample(paths, timing_count)
    resize = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False)
    decoded = {}
    for path in dict.fromkeys([*selected, *timing_paths]):
        image = imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        decoded[path] = image
    images = [resize(image=decoded[path]) for path in selected]
    inputs = batch_tensor(images)
    timing_images = [decoded[path] for path in timing_paths]
    timing_inputs = batch_tensor([resize(image=image) for image in timing_images]) if args.benchmark else None
    del decoded

    original = YOLO(str(weights), task="detect")
    experiment = YOLO(str(weights), task="detect")
    p4, p5 = attention_modules(experiment.model, AAttn)
    postprocess = {"conf": 0.25, "iou": 0.7, "max_det": 300}
    validation_postprocess = {**postprocess, "conf": 0.001}
    predict_args = dict(device=args.device, imgsz=args.imgsz, half=args.half, verbose=False, **postprocess)

    def predict_end_to_end(image):
        tensor = batch_tensor([resize(image=image)])
        return experiment.predict(tensor, **predict_args)[0].boxes.data.detach().cpu()

    parity_count = min(args.parity_images, len(inputs))
    for module in p4:
        module.area = 4
    for tensor in inputs[:parity_count]:
        batch = tensor.unsqueeze(0)
        expected = original.predict(batch, **predict_args)[0].boxes.data.detach().cpu()
        actual = experiment.predict(batch, **predict_args)[0].boxes.data.detach().cpu()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    del original
    print(f"G4 parity passed on {parity_count} images", flush=True)

    backend = experiment.predictor.model
    if args.half != backend.fp16:
        raise RuntimeError("The loaded detector precision does not match the requested precision")
    with weights.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "commit": YOLOV12_COMMIT,
        "checkpoint": str(weights),
        "checkpoint_sha256": checkpoint_hash,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(backend.device),
        "device_selection": args.device,
        "gpu": torch.cuda.get_device_name(backend.device) if backend.device.type == "cuda" else None,
        "requested_precision": "fp16" if args.half else "fp32",
        "attention_backend": "flash_attn_func (FP16)" if backend.device.type == "cuda" and USE_FLASH_ATTN else "explicit PyTorch attention",
        "imgsz": args.imgsz,
        "data": str(args.data.resolve()) if args.data else None,
        "thresholds": {"demo_and_end_to_end": postprocess, "validation": validation_postprocess},
        "parity": {"passed": True, "image_count": parity_count, "images": [str(path) for path in selected[:parity_count]]},
        "demo_images": [str(path) for path in selected[: args.demo_images]],
        "timing_pool": [str(path) for path in timing_paths] if args.benchmark else None,
        "timing_settings": {"warmup": args.warmup, "samples": args.samples, "repeats": args.repeats} if args.benchmark else None,
        "arms": [],
    }
    write_json(out / "summary.json", summary)

    for area in dict.fromkeys([4, *args.areas]):
        for module in p4:
            module.area = area
        if any(module.area != 1 for module in p5):
            raise RuntimeError("P5 area changed during the experiment")
        arm_dir = out / f"G{area}"
        demo_dir = arm_dir / "demo"
        demo_dir.mkdir(parents=True)
        arm = {"p4_area": area, "p5_area": 1, "p4_attention_modules": len(p4), "p5_attention_modules": len(p5)}
        print(f"Running G{area}", flush=True)

        detections = []
        for index, (path, tensor, bgr) in enumerate(zip(selected[: args.demo_images], inputs, images), 1):
            prediction = experiment.predict(tensor.unsqueeze(0), **predict_args)[0]
            image_out = demo_dir / f"{index:02}-{path.stem}.jpg"
            prediction.save(filename=str(image_out), img=bgr)
            if not image_out.is_file():
                raise RuntimeError(f"Demo image was not written: {image_out}")
            detections.append({"source": str(path), "result": str(image_out.relative_to(out)), "boxes": prediction.boxes.data.detach().cpu().tolist()})
        arm["demo"] = detections
        if args.benchmark:
            arm["timing"] = time_forward(backend, timing_inputs, args)
            arm["end_to_end_timing"] = time_inference(
                predict_end_to_end, timing_images, backend.device, args,
                "batch 1, decoded BGR to CPU boxes, including square letterbox, preprocessing, transfers, forward and NMS; excludes file I/O and rendering",
                "PyTorch CUDA allocated memory for model and one full prediction including transfers, forward and NMS; increment relative to post-warmup allocation",
            )
            arm["end_to_end_timing"]["postprocess"] = postprocess

        if args.data:
            validator = DetectionValidator(
                save_dir=arm_dir / "val",
                args=dict(
                    task="detect", mode="val", data=str(args.data.resolve()), split="val", rect=False, cache=False,
                    imgsz=args.imgsz, batch=1, device=args.device, half=args.half, workers=args.workers,
                    save_json=True, plots=False, **validation_postprocess,
                ),
            )
            scores = validator(model=experiment.model)
            label_count = int(validator.nt_per_class.sum())
            if label_count == 0:
                raise RuntimeError("Validation found zero ground-truth labels. Check the dataset labels and validation list.")
            predictions = validator.save_dir / "predictions.json"
            if not predictions.is_file():
                write_json(predictions, [])
            arm["validation"] = {
                "images": len(validator.dataloader.dataset),
                "labels": label_count,
                "metrics": {key: float(value) for key, value in scores.items()},
                "native_metrics": {key: float(value) for key, value in validator.metrics.results_dict.items()},
                "speed_ms_per_image": dict(validator.speed),
                "coco_category_ids": validator.is_coco,
                "predictions": str(predictions.relative_to(out)),
            }
        write_json(arm_dir / "result.json", arm)
        summary["arms"].append(arm)
        write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
