"""Diagnose representative K/V on COCO100 and vary pooling for K and V independently."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from run_cross_area import ATOL, RTOL, SIZE, WEIGHT_SHA, evaluate_coco, forward_tensors


INTERVENTIONS = {
    "G4": ("none", "none"),
    "AvgPool": ("avg", "avg"),
    "MaxK_AvgV": ("max", "avg"),
    "AvgK_MaxV": ("avg", "max"),
    "MaxPool": ("max", "max"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).resolve().parent.parent / "adaptive")
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New or empty diagnosis directory")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")
    return args


def main():
    args = parse_args()
    repo = args.repo.resolve(strict=True)
    pilot_path = args.pilot_summary.resolve(strict=True)
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    env = pilot["environment"]
    ids = env["image_ids"]
    if (
        not pilot["parity"]["passed"] or len(set(ids)) != 100
        or env["physical_gpu_index"] != args.device or env["imgsz"] != SIZE
        or env["batch"] != 1 or env["precision"] != "FP32 (TF32 disabled)" or env["flash_attention"]
    ):
        raise ValueError("Use the verified G4 COCO100 pilot and the same GPU/settings")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Use a new or empty diagnosis directory: {out}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    from area_oracle import load_image
    from fixed_area_experiment import attention_modules, batch_tensor, image_paths, verify_checkout, write_json

    verify_checkout(repo)
    weights = Path(env["checkpoint"])
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Checkpoint SHA differs from the pinned COCO100 pilot")

    import torch
    import ultralytics
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset
    from ultralytics.nn.modules import block
    from attention_diagnostics import observe, summarize_attention
    from cross_area_attention import install_cross_area, set_pooling

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The pinned author package was not imported")
    block.USE_FLASH_ATTN = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if torch.cuda.get_device_name(device) != env["gpu"]:
        raise RuntimeError("CUDA device model differs from the pilot")

    data_file = Path(env["data"])
    data = check_det_dataset(str(data_file), autodownload=False)
    paths = {int(path.stem): path for path in image_paths([Path(data["val"])], IMG_FORMATS)}
    if set(paths) != set(ids):
        raise RuntimeError("COCO100 image IDs differ from the pilot")
    coco = COCO(env["annotations"])
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    inputs = batch_tensor([
        letterbox(image=load_image(paths[i], (coco.imgs[i]["height"], coco.imgs[i]["width"])))
        for i in ids
    ])

    model = YOLO(str(weights), task="detect").model.to(device=device, dtype=torch.float32).eval().fuse(verbose=False)
    p4, p5 = attention_modules(model, block.AAttn)
    stock = [module.forward for module in p4]
    install_cross_area(p4)
    cross = [module.forward for module in p4]

    def activate(key_pool, value_pool, *, stock_g4=True):
        set_pooling(p4, key_pool, value_pooling=value_pool)
        methods = stock if key_pool == "none" and stock_g4 else cross
        for module, forward in zip(p4, methods):
            module.forward = forward
        if any(module.area != 4 for module in p4) or any(module.area != 1 for module in p5):
            raise RuntimeError("P4/P5 area configuration changed")

    # Re-check raw forward parity after the diagnostic K/V switch was added.
    positions = {i: index for index, i in enumerate(ids)}
    parity_ids = pilot["parity"]["image_ids"]
    max_error = 0.0
    with torch.inference_mode():
        for i in parity_ids:
            batch = inputs[positions[i]:positions[i] + 1].to(device)
            activate("none", "none")
            reference = forward_tensors(model(batch))
            activate("none", "none", stock_g4=False)
            actual = forward_tensors(model(batch))
            if len(actual) != len(reference):
                raise RuntimeError("G4 output structure changed")
            for got, want in zip(actual, reference):
                torch.testing.assert_close(got, want, rtol=RTOL, atol=ATOL)
                max_error = max(max_error, float((got - want).abs().max()))
    print(f"G4 raw parity: {len(parity_ids)} images, max absolute error {max_error}", flush=True)

    # Compare both reductions on identical G4 features, then capture actual
    # AvgPool/MaxPool inputs whose deeper feature distributions can differ.
    rows = []
    for feature_path, modes in (("G4", ("avg", "max")), ("AvgPool", ("avg",)), ("MaxPool", ("max",))):
        activate(*INTERVENTIONS[feature_path])
        print(f"Probing Q/K/V and weights: {feature_path}", flush=True)
        image_id = None

        def hook_for(layer):
            def hook(module, args):
                for mode in modes:
                    row = observe(module, args[0], image_id, layer, mode)
                    row["feature_path"] = feature_path
                    rows.append(row)
            return hook

        hooks = [module.register_forward_pre_hook(hook_for(layer)) for layer, module in enumerate(p4, 1)]
        try:
            with torch.inference_mode():
                for image_id, batch in zip(ids, inputs.split(1)):
                    model(batch.to(device))
        finally:
            for hook in hooks:
                hook.remove()

    if len(rows) != 4 * len(p4) * len(ids):
        raise RuntimeError(f"Unexpected number of diagnostic observations: {len(rows)}")
    write_json(out / "attention_observations.json", rows)
    features = summarize_attention(rows)
    write_json(out / "attention_summary.json", features)
    with (out / "attention_by_module.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(features["per_module"][0]))
        writer.writeheader()
        writer.writerows(features["per_module"])

    cases = {}
    for name, (key_pool, value_pool) in INTERVENTIONS.items():
        activate(key_pool, value_pool)
        print(f"Evaluating keys={key_pool}, values={value_pool}: {name}", flush=True)
        metrics, count, path = evaluate_coco(
            model, data_file, coco, ids, out / name, args.device, env["validation_postprocess"],
        )
        confidence = [record["score"] for record in json.loads(path.read_text(encoding="utf-8"))]
        cases[name] = {
            "key_pool": key_pool, "value_pool": value_pool, "metrics": metrics,
            "predictions": str(path.relative_to(out)), "prediction_count": count,
            "confidence_0_25_count": sum(value >= 0.25 for value in confidence),
            "confidence_0_50_count": sum(value >= 0.50 for value in confidence),
        }
        print(f"{name}: {metrics}", flush=True)
    previous = {arm["name"]: arm["metrics"]["map"] for arm in pilot["arms"]}
    replication = {name: cases[name]["metrics"]["map"] - previous[name]
                   for name in ("G4", "AvgPool", "MaxPool")}
    if any(not math.isfinite(delta) for delta in replication.values()):
        raise RuntimeError("Missing or nonfinite replication metric")
    whole = {name: case["metrics"]["map"] for name, case in cases.items()}
    diagnostic = {
        "pilot_summary_sha256": hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
        "parity": {"passed": True, "image_count": len(parity_ids), "max_abs_error": max_error,
                   "rtol": RTOL, "atol": ATOL},
        "environment": env,
        "cases": cases,
        "pilot_map_delta_pp": {name: value * 100 for name, value in replication.items()},
        "contrasts_map_pp": {
            "change_only_k_given_avg_v": (whole["MaxK_AvgV"] - whole["AvgPool"]) * 100,
            "change_only_k_given_max_v": (whole["MaxPool"] - whole["AvgK_MaxV"]) * 100,
            "change_only_v_given_avg_k": (whole["AvgK_MaxV"] - whole["AvgPool"]) * 100,
            "change_only_v_given_max_k": (whole["MaxPool"] - whole["MaxK_AvgV"]) * 100,
            "interaction": (whole["MaxPool"] - whole["MaxK_AvgV"] - whole["AvgK_MaxV"] + whole["AvgPool"]) * 100,
        },
    }
    write_json(out / "diagnosis.json", diagnostic)


if __name__ == "__main__":
    main()
