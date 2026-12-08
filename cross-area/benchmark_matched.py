"""Matched Cross-Area latency and CUDA memory benchmark; no AP re-evaluation."""

import csv
import random
from types import SimpleNamespace


def benchmark_matched(args, detector, model, activate, coco, ids, paths, env, refs, parity, out, names):
    import torch
    from ultralytics.data.augment import LetterBox
    from area_oracle import load_image
    from fixed_area_experiment import batch_tensor, time_forward, time_inference, write_json
    from run_cross_area import SIZE, summarize_timing

    selected = random.Random(args.timing_seed).sample(list(zip(ids, paths)), args.timing_images)
    decoded = [load_image(path, (coco.imgs[i]["height"], coco.imgs[i]["width"])) for i, path in selected]
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    inputs = batch_tensor([letterbox(image=image) for image in decoded])
    arms = [name for name in names if not args.arm or name in args.arm or name == "G4"]
    predict = dict(device=args.device, imgsz=SIZE, half=False, verbose=False, **env["end_to_end_postprocess"])
    activate("G4")
    detector.predict(inputs[:1], **predict)
    backend = detector.predictor.model
    device = torch.device("cuda:0")
    if backend.fp16 or backend.device != device or backend.model is not model:
        raise RuntimeError("Predictor did not reuse the verified fused FP32 detector")

    def predict_end_to_end(image):
        tensor = batch_tensor([letterbox(image=image)])
        return detector.predict(tensor, **predict)[0].boxes.data.detach().cpu()

    forward = {name: [] for name in arms}
    end_to_end = {name: [] for name in arms}
    timing = SimpleNamespace(warmup=args.warmup, samples=len(selected), repeats=1)
    orders = []
    for repeat in range(args.repeats):
        offset = repeat % len(arms)
        order = arms[offset:] + arms[:offset]
        if (repeat // len(arms)) % 2:
            order = list(reversed(order))
        orders.append(order)
        for name in order:
            activate(name)
            print(f"Matched timing repeat {repeat + 1}/{args.repeats}: {name}", flush=True)
            forward[name].append(time_forward(backend, inputs, timing))
            end_to_end[name].append(time_inference(
                predict_end_to_end, decoded, device, timing,
                "resized decoded BGR to CPU detections including letterbox, transfer, forward and NMS",
                "PyTorch CUDA allocated peak including the fused model and inference intermediates",
            ))

    metrics = {name: {"forward": summarize_timing(forward[name], torch),
                      "end_to_end": summarize_timing(end_to_end[name], torch)} for name in arms}
    write_json(out / "benchmark.json", {
        "environment": env, "references": refs, "parity": parity,
        "timing_image_ids": [i for i, _ in selected], "timing_seed": args.timing_seed,
        "warmup_per_arm_per_scope": args.warmup, "repeats": args.repeats,
        "repeat_arm_orders": orders, "metrics": metrics,
        "scope_note": "One shared detector with scorer installed in all arms; absolute CUDA allocated memory includes those 256 parameters even for G4. Image loading and file I/O excluded.",
    })
    rows = []
    for name, values in metrics.items():
        row = {"arm": name}
        for scope, values_scope in values.items():
            for field in ("p50_ms", "p95_ms", "peak_memory_mib", "peak_increment_mib"):
                row[f"{scope}_{field}"] = values_scope[field]
        row["forward_p50_vs_g4_pct"] = 100 * (values["forward"]["p50_ms"] / metrics["G4"]["forward"]["p50_ms"] - 1)
        rows.append(row)
    with (out / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
