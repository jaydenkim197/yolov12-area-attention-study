"""Evaluate frozen G4, AvgPool and learned AttentionPool on held-out COCO100."""

import argparse
import csv
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

from evaluate_finetuned import read_json, sha256
from run_cross_area import ATOL, RTOL, SIZE, WEIGHT_SHA, evaluate_coco, forward_tensors, profile_flops, summarize_timing


ARMS = {"G4": "none", "AvgPool": "avg", "AttentionPool": "attention"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--pool-state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Physical GPU index in PCI_BUS_ID order")
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    return args


def check_references(args):
    pilot = read_json(args.pilot_summary)
    training = read_json(args.training_summary)
    env = pilot["environment"]
    ids = env["image_ids"]
    if (
        not pilot["parity"]["passed"] or len(ids) != 100 or len(set(ids)) != 100
        or env["checkpoint_sha256"] != WEIGHT_SHA or env["physical_gpu_index"] != args.device
        or env["imgsz"] != SIZE or env["batch"] != 1
        or env["precision"] != "FP32 (TF32 disabled)" or env["flash_attention"]
        or len(env["p4"]) != 4 or any(row["areas"] != 4 for row in env["p4"])
        or env["p5_areas"] != [1] * 4
    ):
        raise ValueError("Evaluation must match the verified COCO100 pilot")
    if (
        not training["parity"]["passed"] or training["commit"] != env["commit"]
        or training["checkpoint_sha256"] != WEIGHT_SHA or training["physical_gpu_index"] != args.device
        or training["pool_state_sha256"] != sha256(args.pool_state)
        or training["frozen_detector_state_sha256_before"] != training["frozen_detector_state_sha256_after"]
        or training["completed_epochs"] != len(training["history"])
        or not 1 <= training["selected_epoch"] <= training["completed_epochs"]
    ):
        raise ValueError("Training summary, frozen detector or learned score state did not match")
    train, dev = (training["splits"][name]["image_ids"] for name in ("train", "dev"))
    train_ids, dev_ids, heldout = set(train), set(dev), set(ids)
    if (
        not train_ids or not dev_ids or len(train_ids) != len(train) or len(dev_ids) != len(dev)
        or train_ids & dev_ids or (train_ids | dev_ids) & heldout
    ):
        raise ValueError("Training, development and COCO100 must have disjoint image IDs")
    reference_arms = {arm["name"]: arm for arm in pilot["arms"] if arm["name"] in ("G4", "AvgPool")}
    if set(reference_arms) != {"G4", "AvgPool"}:
        raise ValueError("Expect archived G4 and AvgPool predictions")
    return env, training, reference_arms


def write_report(out, summary):
    rows = []
    avg_map = next(arm["metrics"]["map"] for arm in summary["arms"] if arm["name"] == "AvgPool")
    for arm in summary["arms"]:
        metrics = arm["metrics"]
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in metrics.values()):
            raise ValueError(f"{arm['name']}: invalid COCO AP")
        rows.append({
            "model": arm["name"],
            "map_pct": metrics["map"] * 100,
            "ap_small_pct": metrics["ap_small"] * 100,
            "ap_medium_pct": metrics["ap_medium"] * 100,
            "ap_large_pct": metrics["ap_large"] * 100,
            "map_vs_avgpool_pp": (metrics["map"] - avg_map) * 100,
            "forward_p50_ms": arm["forward"]["p50_ms"],
            "forward_p95_ms": arm["forward"]["p95_ms"],
            "end_to_end_p50_ms": arm["end_to_end"]["p50_ms"],
            "end_to_end_p95_ms": arm["end_to_end"]["p95_ms"],
            "parameters": arm["parameters"],
            "flops": arm["flops"]["total"],
        })
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# COCO100 Attention Pooling 비교",
        "",
        "같은 고정 YOLOv12-N turbo에서 P4의 대표 토큰 가중치만 학습했습니다.",
        "",
        "| 모델 | mAP50–95 | AP Small | AP Medium | AP Large | AvgPool 대비 mAP | "
        "Forward p50/p95 (ms) | E2E p50/p95 (ms) | Parameters | FLOPs (G) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model} | {map_pct:.4f}% | {ap_small_pct:.4f}% | {ap_medium_pct:.4f}% | {ap_large_pct:.4f}% | "
            "{map_vs_avgpool_pp:+.4f}%p | {forward_p50_ms:.3f}/{forward_p95_ms:.3f} | "
            "{end_to_end_p50_ms:.3f}/{end_to_end_p95_ms:.3f} | {parameters:,} | {gflops:.6f} |".format(
                **row, gflops=row["flops"] / 1e9,
            )
        )
    lines.extend(("", "원본 지표, 샘플별 지연시간과 학습 조건은 [summary.json](summary.json)에 있습니다.", ""))
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def account_attention_flops(arms, geometry):
    avg, learned = (next(arm["flops"] for arm in arms if arm["name"] == name)
                    for name in ("AvgPool", "AttentionPool"))
    elements = sum(row["height"] * row["width"] * row["channels"] for row in geometry)
    score_ops = 2 * elements
    weighted_ops = 4 * elements
    centered_ops = sum(row["height"] * row["width"] + 2 * row["areas"] * row["channels"] for row in geometry)
    prior, current = avg["counted_operators"], learned["counted_operators"]
    bmm_delta = current["aten::bmm"] - prior["aten::bmm"]
    mm_delta = sum(current.get(key, 0) - prior.get(key, 0) for key in ("aten::mm", "aten::addmm"))
    score_profiled = bmm_delta + mm_delta - weighted_ops
    if bmm_delta < weighted_ops or score_profiled not in (0, score_ops):
        raise RuntimeError("Profiler FLOP changes do not match the learned score and weighted K/V reductions")
    learned.update(
        avg_pool_flops=avg["avg_pool_flops"],
        weighted_pool_flops_in_profile=weighted_ops,
        pooling_score_flops=score_ops,
        pooling_score_flops_in_profile=score_profiled,
        centered_pool_flops=centered_ops,
        total=learned["total"] + avg["avg_pool_flops"] + centered_ops + score_ops - score_profiled,
    )


def main():
    args = parse_args()
    env, training, archived = check_references(args)
    repo = args.repo.resolve(strict=True)
    weights = Path(env["checkpoint"]).resolve(strict=True)
    data_file = Path(env["data"]).resolve(strict=True)
    if sha256(weights) != WEIGHT_SHA:
        raise ValueError("The pinned YOLOv12-N turbo checkpoint changed")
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
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.nn.modules import block

    from area_oracle import load_image
    from attention_pooling import attention_pool_weights, install_attention_pooling
    from cross_area_attention import _append_representatives, set_pooling
    from fixed_area_experiment import (
        YOLOV12_COMMIT, attention_modules, batch_tensor, image_paths,
        time_forward, time_inference, verify_checkout, write_json,
    )

    verify_checkout(repo)
    if env["commit"] != YOLOV12_COMMIT or Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The pinned author package was not imported")
    block.USE_FLASH_ATTN = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "RTX 3090" not in gpu or gpu != env["gpu"]:
        raise RuntimeError(f"Use the same RTX 3090 as the pilot, got {gpu}")

    coco = COCO(env["annotations"])
    data = check_det_dataset(str(data_file), autodownload=False)
    paths = image_paths([Path(data["val"])], IMG_FORMATS)
    ids = env["image_ids"]
    if [int(path.stem) for path in paths] != ids or any(
        coco.imgs[image_id]["file_name"] != path.name for image_id, path in zip(ids, paths)
    ):
        raise ValueError("COCO100 files do not match the archived image IDs")
    order = random.Random(42).sample(list(zip(ids, paths)), len(ids))
    decoded = [load_image(path, (coco.imgs[i]["height"], coco.imgs[i]["width"])) for i, path in order]
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    inputs = batch_tensor([letterbox(image=image) for image in decoded])

    detector = YOLO(str(weights), task="detect")
    stock_count = sum(parameter.numel() for parameter in detector.model.parameters())
    model = detector.model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
    p4, p5 = attention_modules(model, block.AAttn)
    if len(p4) != 4 or len(p5) != 4:
        raise RuntimeError("The P4/P5 geometry differs from the pilot")
    native = [module.forward for module in p4]
    queries = install_attention_pooling(p4)
    patched = [module.forward for module in p4]
    pool_count = sum(parameter.numel() for parameter in queries)
    named = {name: parameter for name, parameter in model.named_parameters() if name.endswith(".pool_query")}
    state = torch.load(args.pool_state, map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict) or state.keys() != named.keys() or len(named) != 4
        or any(not torch.is_tensor(value) or value.shape != named[name].shape or value.dtype != torch.float32
               or not torch.isfinite(value).all() for name, value in state.items())
        or all(not torch.count_nonzero(value) for value in state.values())
    ):
        raise ValueError("The trained score state is not a finite, learned vector for each P4 module")

    def activate(name):
        pooling = ARMS[name]
        set_pooling(p4, pooling)
        for module, forward in zip(p4, native if pooling == "none" else patched):
            module.forward = forward

    with torch.inference_mode():
        parity = {"passed": False, "image_ids": [image_id for image_id, _ in order[:20]],
                  "rtol": RTOL, "atol": ATOL, "max_abs_error": 0.0}
        for batch in inputs[:20].split(1):
            sample = batch.to(device)
            activate("AvgPool")
            expected = forward_tensors(model(sample))
            activate("AttentionPool")
            actual = forward_tensors(model(sample))
            if len(actual) != len(expected):
                raise RuntimeError("Uniform AttentionPool changed the detector output structure")
            for result, reference in zip(actual, expected):
                torch.testing.assert_close(result, reference, rtol=RTOL, atol=ATOL)
                parity["max_abs_error"] = max(parity["max_abs_error"], float((result - reference).abs().max()))
        parity["passed"] = True
        for name, parameter in named.items():
            parameter.copy_(state[name].to(device))
    print(f"Uniform AttentionPool reproduces AvgPool on {len(parity['image_ids'])} inputs.", flush=True)

    summary = {
        "environment": {
            **env, "torch": str(torch.__version__), "python": sys.version.split()[0], "cuda": torch.version.cuda,
            "parameter_convention": "unfused detector parameters plus score vectors only when used",
            "flops_convention": (
                "640x640 batch-1 fused forward, profiled Conv2d and matrix multiplies, AvgPool and "
                "AttentionPool score and centered reduction arithmetic. Softmax, memory, and other "
                "elementwise operations excluded. Multiply and add count separately."
            ),
        },
        "references": {"pilot_summary_sha256": sha256(args.pilot_summary),
                       "training_summary_sha256": sha256(args.training_summary)},
        "training": {key: training[key] for key in (
            "recipe", "splits", "history", "selected_epoch", "pool_state_sha256",
            "frozen_detector_state_sha256_before", "frozen_detector_state_sha256_after",
        )},
        "uniform_avgpool_parity": parity,
        "arms": [],
    }
    write_json(out / "summary.json", summary)

    for name, pooling in ARMS.items():
        activate(name)
        print(f"Evaluating COCO100: {name}", flush=True)
        metrics, count, predictions = evaluate_coco(
            model, data_file, coco, ids, out / name, args.device, env["validation_postprocess"],
        )
        prediction_sha = sha256(predictions)
        if name in archived:
            old = archived[name]
            archived_sha = sha256(args.pilot_summary.parent / old["predictions"])
            if prediction_sha != archived_sha or metrics != old["metrics"] or count != old["prediction_count"]:
                raise RuntimeError(f"{name} did not reproduce the archived COCO100 predictions and AP")
        arm = {
            "name": name, "pooling": pooling, "metrics": metrics, "prediction_count": count,
            "predictions": str(predictions.relative_to(out)), "predictions_sha256": prediction_sha,
            "archived_predictions_identical": True if name in archived else None,
            "parameters": stock_count + (pool_count if pooling == "attention" else 0),
            "flops": profile_flops(model, inputs[:1].to(device), env["p4"], pooling, torch),
        }
        summary["arms"].append(arm)
        write_json(out / name / "result.json", arm)
        write_json(out / "summary.json", summary)
        print(f"{name} mAP50–95: {metrics['map'] * 100:.4f}%", flush=True)

    account_attention_flops(summary["arms"], env["p4"])
    predict = dict(device=args.device, imgsz=SIZE, half=False, verbose=False, **env["end_to_end_postprocess"])
    activate("G4")
    detector.predict(inputs[:1], **predict)
    backend = detector.predictor.model
    if backend.fp16 or backend.device != device or backend.model is not model:
        raise RuntimeError("Predictor did not reuse the fused FP32 detector")

    def predict_end_to_end(image):
        tensor = batch_tensor([letterbox(image=image)])
        return detector.predict(tensor, **predict)[0].boxes.data.detach().cpu()

    forward = {name: [] for name in ARMS}
    end_to_end = {name: [] for name in ARMS}
    names = list(ARMS)
    timing_args = SimpleNamespace(warmup=30, samples=len(ids), repeats=1)
    for repeat in range(3):
        for name in names[repeat:] + names[:repeat]:
            activate(name)
            print(f"Timing repeat {repeat + 1}/3: {name}", flush=True)
            forward[name].append(time_forward(backend, inputs, timing_args))
            end_to_end[name].append(time_inference(
                predict_end_to_end, decoded, device, timing_args,
                "decoded BGR to CPU detections including letterbox, transfer, forward and NMS",
                "PyTorch CUDA allocated peak including the fused model and inference intermediates",
            ))
    for arm in summary["arms"]:
        name = arm["name"]
        arm.update(forward=summarize_timing(forward[name], torch), end_to_end=summarize_timing(end_to_end[name], torch))
        write_json(out / name / "result.json", arm)

    # Probe the learned distribution outside timed evaluation. Recompute only
    # the projected K of the features actually produced by each upstream stage.
    pools = [[] for _ in p4]
    other_area = {name: [[] for _ in p4] for name in ("AvgPool", "AttentionPool")}

    def capture(name, pool_bucket, cross_bucket):
        def hook(module, positional):
            feature = positional[0]
            batch, channels, height, width = feature.shape
            total_areas = batch * module.area
            tokens = height * width // module.area
            projected = module.qk(feature).flatten(2).transpose(1, 2).reshape(
                total_areas, tokens, 2 * channels,
            )
            query, key = projected.split(channels, dim=-1)
            if name == "AttentionPool":
                distribution = attention_pool_weights(module, key)
                entropy = -(distribution * distribution.clamp_min(torch.finfo(distribution.dtype).tiny).log()).sum(dim=-1)
                pool_bucket.append(torch.stack((entropy.exp(), distribution.max(dim=-1).values), dim=-1).cpu())
                key, _ = module._cross_area_attention_pool(key, key, batch, module.area)
            else:
                key = _append_representatives(key, batch, module.area, "avg", height=height, width=width)
            query = query.transpose(1, 2).view(total_areas, module.num_heads, module.head_dim, tokens)
            key = key.transpose(1, 2).view(total_areas, module.num_heads, module.head_dim, tokens + module.area)
            scores = (query.transpose(-2, -1) @ key) * (module.head_dim ** -0.5)
            weights = torch.exp(scores - scores.max(dim=-1, keepdim=True).values)
            representatives = (weights / weights.sum(dim=-1, keepdim=True))[..., -module.area:]
            own_indices = torch.arange(total_areas, device=feature.device).remainder(module.area)
            own_indices = own_indices.view(total_areas, 1, 1, 1).expand(-1, module.num_heads, tokens, 1)
            own = representatives.gather(-1, own_indices).squeeze(-1)
            cross_bucket.append((representatives.sum(dim=-1) - own).mean(dim=(1, 2)).cpu())
        return hook

    for name, buckets in other_area.items():
        activate(name)
        hooks = [module.register_forward_pre_hook(capture(name, pool_bucket, cross_bucket))
                 for module, pool_bucket, cross_bucket in zip(p4, pools, buckets)]
        try:
            with torch.inference_mode():
                for sample in inputs.split(1):
                    model(sample.to(device))
        finally:
            for hook in hooks:
                hook.remove()
    summary["pooling_weights"] = [
        {
            "p4_module": index,
            "pool_query_l2": float(queries[index - 1].detach().norm()),
            "mean_effective_tokens_exp_entropy": float(observed[:, 0].mean()),
            "mean_maximum_token_weight": float(observed[:, 1].mean()),
            "p95_maximum_token_weight": float(observed[:, 1].quantile(0.95)),
            "observed_regions": len(observed),
        }
        for index, observed in enumerate((torch.cat(bucket) for bucket in pools), 1)
    ]
    summary["cross_area_attention_weights"] = {
        name: {
            "scope": "mean detector attention mass on the three representatives from other areas",
            "mean": float(torch.cat([torch.cat(bucket) for bucket in buckets]).mean()),
            "mean_by_p4_module": [float(torch.cat(bucket).mean()) for bucket in buckets],
            "observed_regions": sum(len(torch.cat(bucket)) for bucket in buckets),
        }
        for name, buckets in other_area.items()
    }
    write_json(out / "summary.json", summary)
    write_report(out, summary)


if __name__ == "__main__":
    main()
