"""Paired FP32 timing and diagnostic CUDA profiling for the pinned turbo detector.
Run on the target GPU; no validation annotations or new detector training required.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from fixed_area_experiment import (YOLOV12_COMMIT, attention_modules,
                                   batch_tensor, image_paths, verify_checkout, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True,
                   help="Image list, directory or development images.json manifest")
    p.add_argument("--selector", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--areas", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--images", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--diagnostic-images", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trace", action="store_true", help="Separate torch.profiler trace per arm")
    a = p.parse_args()
    if not a.device.isdecimal() or min(a.images, a.repeats, a.warmup, a.diagnostic_images) < 1:
        p.error("Specify one CUDA device and positive sample counts")
    if 4 not in a.areas or len(set(a.areas)) != len(a.areas) or any(x < 1 or 1600 % x for x in a.areas):
        p.error("Areas must be distinct divisors of 1600 and include 4")
    repo, weights = a.repo.resolve(), a.weights.resolve(strict=True)
    verify_checkout(repo)
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise ValueError("Use a new or empty output directory")
    sys.path.insert(0, str(repo))
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.device

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS
    from ultralytics.nn.modules.block import AAttn, USE_FLASH_ATTN
    from ultralytics.utils.patches import imread
    from eval_area_selector import AreaRouter, read_selector
    from train_area_selector import P4_LAYER

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("Wrong author package imported")
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if USE_FLASH_ATTN:
        raise RuntimeError("Use the original experiment's explicit PyTorch attention backend")
    with weights.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    src = a.source.resolve(strict=True)
    if src.suffix.lower() == ".json":
        records = json.loads(src.read_text(encoding="utf-8-sig"))
        paths = image_paths([Path(r["path"]) for r in records], IMG_FORMATS)
    else:
        paths = image_paths([src], IMG_FORMATS)
    paths = random.Random(a.seed).sample(paths, min(a.images, len(paths)))
    resize = LetterBox(new_shape=(640, 640), auto=False)
    raw = [imread(str(path)) for path in paths]
    if any(x is None for x in raw):
        raise RuntimeError("Image decode failed")
    cpu_inputs = [batch_tensor([resize(image=x)]) for x in raw]
    detector = YOLO(str(weights), task="detect")
    predict_args = dict(device=a.device, imgsz=640, half=False, verbose=False,
                        conf=0.25, iou=0.7, max_det=300)
    def end_to_end(image):
        return detector.predict(batch_tensor([resize(image=image)]),
                                **predict_args)[0].boxes.data.detach().cpu()

    end_to_end(raw[0])
    backend = detector.predictor.model
    if backend.fp16 or backend.model is not detector.model:
        raise RuntimeError("Expected same FP32 model in the backend")
    model = backend.model.eval().requires_grad_(False)
    p4, p5 = attention_modules(model, AAttn)
    router = None
    if a.selector:
        checkpoint = read_selector(a.selector, False)
        if checkpoint["base_checkpoint_sha256"] != sha or set(checkpoint["areas"]) - set(a.areas):
            raise ValueError("Selector provenance or area candidates mismatch")
        router = AreaRouter(model, p4, p5, checkpoint, device)
        router.handle.remove()
    arms = [str(x) for x in a.areas] + (["learned"] if router else [])
    active = None
    route_handle = None
    diagnostic = False
    route_host = []
    route_parts = []

    def routed_hook(module, inputs):
        if not diagnostic:
            return router.route(module, inputs)
        start = perf_counter()
        with torch.profiler.record_function("selector.routing"):
            result = router.route(module, inputs)
        route_host.append((perf_counter() - start) * 1000)
        return result

    def activate(arm):
        nonlocal active, route_handle
        if active == arm:
            return
        if route_handle is not None:
            route_handle.remove()
            route_handle = None
        for m in p4:
            m.area = 4 if arm == "learned" else int(arm)
        if arm == "learned":
            route_handle = model.model[P4_LAYER].register_forward_pre_hook(routed_hook)
        active = arm

    def synchronize():
        torch.cuda.synchronize(device)

    def stats(values):
        values = torch.tensor(values, dtype=torch.float64)
        return {"mean_ms": values.mean().item(),
                "p50_ms": values.quantile(.50).item(),
                "p95_ms": values.quantile(.95).item(),
                "n": values.numel()}

    rows = []
    rng = random.Random(a.seed)
    with torch.inference_mode():
        for scope in ("forward", "end_to_end"):
            for arm in arms:
                activate(arm)
                for i in range(a.warmup):
                    j = i % len(paths)
                    if scope == "forward":
                        backend(cpu_inputs[j].to(device))
                    else:
                        end_to_end(raw[j])
                synchronize()
            for repeat in range(a.repeats):
                indices = list(range(len(paths)))
                rng.shuffle(indices)
                for j in indices:
                    order = arms.copy()
                    rng.shuffle(order)
                    batch = cpu_inputs[j].to(device) if scope == "forward" else None
                    for arm in order:
                        activate(arm)
                        synchronize()
                        start = perf_counter()
                        if scope == "forward":
                            backend(batch)
                        else:
                            end_to_end(raw[j])
                        synchronize()
                        rows.append({"scope": scope, "repeat": repeat,
                                     "image": str(paths[j]), "arm": arm,
                                     "area": router.last_area if arm == "learned" else int(arm),
                                     "ms": (perf_counter() - start) * 1000})
    with (a.out / "paired_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    timings = {scope: {arm: stats([r["ms"] for r in rows if r["scope"] == scope and r["arm"] == arm])
                       for arm in arms} for scope in ("forward", "end_to_end")}
    pairs = {(r["scope"], r["repeat"], r["image"], r["arm"]): r["ms"] for r in rows}
    paired_deltas = {scope: {arm: stats([r["ms"] - pairs[(scope, r["repeat"], r["image"], "4")]
                                       for r in rows if r["scope"] == scope and r["arm"] == arm])
                             for arm in arms} for scope in timings}
    # This is the same p50-based objective input used by train_area_selector.py.
    # Use train/dev images (not final val2017) when generating costs for tuning.
    write_json(a.out / "area_costs.json", {str(x): timings["forward"][str(x)]["p50_ms"] for x in a.areas})
    write_json(a.out / "timing_summary.json", {
        "author_commit": YOLOV12_COMMIT, "checkpoint_sha256": sha,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device), "device_selection": a.device,
        "precision": "fp32", "tf32": False, "backend": "explicit PyTorch attention",
        "source": str(src), "seed": a.seed, "images": len(paths),
        "repeats": a.repeats, "warmup": a.warmup,
        "timings": timings, "paired_deltas_vs_G4": paired_deltas,
        "scope": "Disk decode excluded; forward input already on GPU; end-to-end includes CPU output.",
    })

    # Diagnostic events are collected separately; hooks perturb execution.
    # Nested P4/P5 AAttn times are inclusive subsets of the corresponding top-level layer.
    if route_handle is not None:
        route_handle.remove()
        route_handle = None
    active = None
    event_pairs = defaultdict(list)
    handles = []
    def instrument(module, name):
        stack = []
        def pre(_m, _inputs):
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            stack.append(start)
        def post(_m, _inputs, _output):
            stop = torch.cuda.Event(enable_timing=True)
            stop.record()
            event_pairs[name].append((stack.pop(), stop))
        handles.extend([module.register_forward_pre_hook(pre), module.register_forward_hook(post)])
    for i, layer in enumerate(model.model):
        instrument(layer, f"layer_{i:02d}")
    for m in p4:
        instrument(m, "P4_AAttn_total")
    for m in p5:
        instrument(m, "P5_AAttn_total")
    if router:
        instrument(router.selector, "selector_MLP")
        original_pool = router.pool_feature
        def measured_pool(x):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            y = original_pool(x)
            stop.record()
            event_pairs["selector_pool"].append((start, stop))
            return y
        router.pool_feature = measured_pool
    diagnostic = True
    detail = {}
    try:
        with torch.inference_mode():
            for arm in arms:
                activate(arm)
                samples = defaultdict(list)
                for j in range(min(a.diagnostic_images, len(paths))):
                    batch = cpu_inputs[j].to(device)
                    synchronize()
                    event_pairs.clear()
                    route_host.clear()
                    backend(batch)
                    synchronize()
                    for name, events in event_pairs.items():
                        samples[name].append(sum(start.elapsed_time(stop) for start, stop in events))
                    if route_host:
                        samples["selector_route_host_wall"].append(sum(route_host))
                detail[arm] = {name: stats(values) for name, values in samples.items()}
    finally:
        for h in handles:
            h.remove()
        if router:
            router.pool_feature = original_pool
        diagnostic = False
    write_json(a.out / "diagnostic_stages.json", {
        "stages": detail,
        "scope": "CUDA event intervals on current stream, inclusive/nested and instrumented; not additive to baseline wall time. Layer 06 includes routing in learned arm. Route host wall includes argmax.item synchronization and may include pending GPU work.",
    })

    if a.trace:
        with torch.inference_mode():
            for arm in arms:
                activate(arm)
                batch = cpu_inputs[0].to(device)
                backend(batch)
                synchronize()
                diagnostic = True  # marks selector routing in the trace, without event hooks
                try:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA],
                                                record_shapes=True, profile_memory=True) as prof:
                        with torch.profiler.record_function("study.end_to_end"):
                            end_to_end(raw[0])
                        synchronize()
                    prof.export_chrome_trace(str(a.out / f"trace_{arm}.json"))
                    (a.out / f"ops_{arm}.txt").write_text(
                        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40),
                        encoding="utf-8")
                finally:
                    diagnostic = False
    if route_handle is not None:
        route_handle.remove()
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
