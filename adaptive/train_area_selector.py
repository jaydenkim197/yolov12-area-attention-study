"""Train a P4 Area Selector with native YOLOv12 loss and a fixed forward-cost table."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from area_oracle import load_image, prepare_batch, read_manifest
from fixed_area_experiment import YOLOV12_COMMIT, attention_modules, verify_checkout, write_json


P4_LAYER = 6
POOL_GRID = (2, 2)
FEATURE_COUNT = 512
IMAGE_SIZE = 640
LEARNING_RATE = 0.001


def make_selector(feature_count, class_count):
    from torch import nn

    return nn.Sequential(nn.Linear(feature_count, 32), nn.ReLU(), nn.Linear(32, class_count))


def pool_p4_feature(feature):
    from torch.nn.functional import adaptive_avg_pool2d

    return adaptive_avg_pool2d(feature.float(), POOL_GRID).flatten(1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="Author checkout at " + YOLOV12_COMMIT)
    parser.add_argument("--weights", type=Path, required=True, help="Local author YOLOv12-N turbo checkpoint")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--dev-annotations", type=Path, required=True)
    parser.add_argument("--area-costs", required=True, help="JSON object or file mapping area counts to measured forward p50 in ms")
    parser.add_argument("--areas", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--lambda", dest="lambda_weight", type=float, required=True, help="Weight of the G4-normalized latency")
    parser.add_argument("--device", default="0", help="Single CUDA device index or cpu")
    parser.add_argument("--half", action="store_true", help="Use FP16 detector forward with FP32 loss and selector")
    parser.add_argument("--out", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--epochs", type=int, default=20, help="Selector epochs, at most 20")
    parser.add_argument("--batch-size", type=int, default=128, help="Selector training batch size; detector always uses 1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("--device must be cpu or a single numeric CUDA device index")
    if args.half and args.device == "cpu":
        parser.error("--half requires CUDA")
    if not 1 <= args.epochs <= 20 or args.batch_size < 1:
        parser.error("--epochs must be in [1, 20] and --batch-size must be positive")
    if not math.isfinite(args.lambda_weight) or args.lambda_weight < 0:
        parser.error("--lambda must be finite and nonnegative")
    if len(args.areas) < 2 or len(set(args.areas)) != len(args.areas) or any(
        area < 1 or (IMAGE_SIZE // 16) ** 2 % area for area in args.areas
    ):
        parser.error("--areas must specify at least two distinct divisors of the P4 token count (1600)")
    args.loss_areas = list(dict.fromkeys([*args.areas, 4]))
    try:
        raw_costs = args.area_costs
        if not raw_costs.lstrip().startswith("{"):
            raw_costs = Path(raw_costs).read_text(encoding="utf-8-sig")
        table = json.loads(raw_costs)
        args.costs = {area: float(table[str(area)]) for area in args.loss_areas}
        if any(not math.isfinite(value) or value <= 0 for value in args.costs.values()):
            raise ValueError("latencies must be finite positive numbers")
    except (OSError, TypeError, KeyError, ValueError) as error:
        parser.error(f"--area-costs must supply each candidate's latency and G4: {error}")
    return args


def collect_split(name, coco, images, model, p4, p5, criterion, category_index, resize, device, dtype, loss_areas):
    import torch

    features = []
    losses = []
    pooled = None

    def capture(_module, inputs):
        nonlocal pooled
        if pooled is None:
            pooled = pool_p4_feature(inputs[0])

    if not any(coco.imgToAnns[image_id] for image_id in images):
        raise ValueError(f"The {name} split contains no annotated images")
    print(f"Collecting {name}: {len(images)} images × {len(loss_areas)} fixed areas", flush=True)
    with model.model[P4_LAYER].register_forward_pre_hook(capture), torch.no_grad():
        for index, (image_id, path) in enumerate(images.items(), 1):
            pooled = None
            meta = coco.imgs[image_id]
            image = load_image(path, (meta["height"], meta["width"]))
            batch, _ = prepare_batch(image, coco.imgToAnns[image_id], category_index, resize, device, dtype)
            image_losses = []
            for area in loss_areas:
                for module in p4:
                    module.area = area
                output = model(batch["img"])
                if not isinstance(output, tuple) or len(output) != 2 or not isinstance(output[1], list):
                    raise RuntimeError("Expected raw feature maps from the original detection head")
                total, _ = criterion([feature.float() for feature in output[1]], batch)
                image_losses.append(total.reshape(()))
            if pooled is None or pooled.shape != (1, FEATURE_COUNT):
                raise RuntimeError("Expected batch-1 P4 input with 128 channels after 2×2 pooling")
            features.append(pooled[0].cpu())
            losses.append(torch.stack(image_losses).cpu())
            if index % 100 == 0 or index == len(images):
                print(f"{name}: {index}/{len(images)} images", flush=True)
    if any(module.area != 1 for module in p5):
        raise RuntimeError("P5 area changed during loss collection")
    data = {"image_ids": list(images), "features": torch.stack(features), "losses": torch.stack(losses)}
    if not torch.isfinite(data["features"]).all() or not torch.isfinite(data["losses"]).all():
        raise RuntimeError(f"Non-finite features or loss values in {name}")
    return data


def route_targets(data, args, reference_loss):
    import torch

    candidate_losses = data["losses"][:, [args.loss_areas.index(area) for area in args.areas]]
    latency = torch.tensor([args.costs[area] for area in args.areas], dtype=torch.float64)
    costs = (candidate_losses.double() / reference_loss
             + args.lambda_weight * (latency / args.costs[4]))
    if not torch.isfinite(costs).all():
        raise ValueError("The loss and latency weights must yield finite routing costs")
    # Match Oracle's deterministic exact-tie rule: lower latency, then fewer areas.
    ranked = sorted(range(len(args.areas)), key=lambda index: (args.costs[args.areas[index]], args.areas[index]))
    labels = torch.tensor(ranked)[costs[:, ranked].argmin(dim=1)]
    return labels, candidate_losses, costs.to(dtype=torch.float32)


def train_selector(train, dev, args, device, out, provenance):
    import torch
    from torch.nn.functional import cross_entropy

    reference_loss = train["losses"][:, args.loss_areas.index(4)].mean().item()
    if reference_loss <= 0:
        raise ValueError("The G4 mean native loss on the training split must be positive")
    train_labels, _, _ = route_targets(train, args, reference_loss)
    dev_labels, dev_losses, dev_costs = route_targets(dev, args, reference_loss)
    # Floor the standard deviation of near-constant features before dividing.
    feature_mean = train["features"].mean(dim=0)
    feature_std = train["features"].std(dim=0, unbiased=False).clamp_min(1e-6)
    train_input = ((train["features"] - feature_mean) / feature_std).to(device)
    dev_input = ((dev["features"] - feature_mean) / feature_std).to(device)
    train_targets = train_labels.to(device)
    dev_targets = dev_labels.to(device)
    for name, data, labels in (("train", train, train_labels), ("dev", dev, dev_labels)):
        torch.save({**data, "loss_areas": args.loss_areas, "areas": args.areas, "target_indices": labels},
                   out / f"{name}_cache.pt")
    write_json(out / "labels.json", {
        name: {image_id: args.areas[index] for image_id, index in zip(data["image_ids"], labels.tolist())}
        for name, data, labels in (("train", train, train_labels), ("dev", dev, dev_labels))
    })

    selector = make_selector(FEATURE_COUNT, len(args.areas)).to(device)
    optimizer = torch.optim.AdamW(selector.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(args.seed)
    image_indices = torch.arange(len(dev_labels))
    dev_oracle_cost = dev_costs[image_indices, dev_labels].mean().item()
    latency = torch.tensor([args.costs[area] for area in args.areas], dtype=torch.float64)
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        selector.train()
        loss_sum = torch.zeros((), device=device)
        order = torch.randperm(len(train_targets), generator=generator).to(device)
        for indices in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(selector(train_input[indices]), train_targets[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indices)
        selector.eval()
        with torch.no_grad():
            logits = selector(dev_input)
            routed = logits.argmax(dim=1).cpu()
            dev_ce = cross_entropy(logits, dev_targets).item()
        stats = {
            "epoch": epoch,
            "train_cross_entropy": loss_sum.item() / len(train_targets),
            "dev_cross_entropy": dev_ce,
            "dev_route_accuracy": (routed == dev_labels).float().mean().item(),
            "dev_selected_mean_native_loss": dev_losses[image_indices, routed].mean().item(),
            "dev_selected_mean_cost": dev_costs[image_indices, routed].mean().item(),
            "dev_estimated_forward_ms": latency[routed].mean().item(),
            "dev_selected_area_counts": dict(zip(args.areas, torch.bincount(routed, minlength=len(args.areas)).tolist())),
        }
        if any(not math.isfinite(value) for value in stats.values() if isinstance(value, float)):
            raise RuntimeError(f"Non-finite training statistic at epoch {epoch}")
        history.append(stats)
        if best is None or (stats["dev_selected_mean_cost"], dev_ce) < (
            best["dev_selected_mean_cost"], best["dev_cross_entropy"]
        ):
            best = stats
            torch.save({
                "state_dict": {key: value.detach().cpu() for key, value in selector.state_dict().items()},
                "areas": args.areas,
                "feature_mean": feature_mean,
                "feature_std": feature_std,
                "pool_grid": list(POOL_GRID),
                "p4_layer": P4_LAYER,
                "imgsz": IMAGE_SIZE,
                "forward_half": args.half,
                "epoch": epoch,
                "lambda_weight": args.lambda_weight,
                "base_checkpoint_sha256": provenance["base_checkpoint_sha256"],
                "commit": YOLOV12_COMMIT,
            }, out / "selector.pt")
        write_json(out / "history.json", history)
        print(f"Selector epoch {epoch}/{args.epochs}: dev cost {stats['dev_selected_mean_cost']:.6f}, "
              f"route accuracy {stats['dev_route_accuracy']:.1%}", flush=True)

    write_json(out / "summary.json", {
        **provenance,
        "areas": args.areas,
        "loss_areas": args.loss_areas,
        "lambda_weight": args.lambda_weight,
        "measured_fixed_forward_p50_ms": args.costs,
        "loss_normalizer": {"scope": "G4 mean native loss on selector training split", "value": reference_loss},
        "routing": "native loss / train G4 mean loss + lambda * fixed forward p50 / G4 forward p50",
        "selector": {"input": FEATURE_COUNT, "hidden": 32, "pool_grid": list(POOL_GRID),
                     "normalization": "train-only feature mean/std", "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                     "weight_decay": 0.01, "training_batch_size": args.batch_size, "seed": args.seed},
        "epochs_run": args.epochs,
        "best": best,
        "dev_oracle_mean_cost": dev_oracle_cost,
        "train_count": len(train_labels),
        "dev_count": len(dev_labels),
        "train_target_area_counts": dict(zip(args.areas, torch.bincount(train_labels, minlength=len(args.areas)).tolist())),
        "dev_target_area_counts": dict(zip(args.areas, torch.bincount(dev_labels, minlength=len(args.areas)).tolist())),
        "scope": "Selector development metrics. Estimated forward cost excludes selector and routing overhead.",
    })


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
    from ultralytics.nn.modules.block import AAttn, USE_FLASH_ATTN
    from ultralytics.nn.tasks import attempt_load_one_weight

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The author checkout was not imported")
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    dtype = torch.float16 if args.half else torch.float32
    categories = coco80_to_coco91_class()
    category_index = {value: index for index, value in enumerate(categories)}
    train_coco = COCO(str(args.train_annotations.resolve(strict=True)))
    dev_coco = COCO(str(args.dev_annotations.resolve(strict=True)))
    if sorted(train_coco.cats) != categories or sorted(dev_coco.cats) != categories:
        raise ValueError("Both splits must contain the 80 official COCO detection categories")
    train_images = read_manifest(args.train_manifest.resolve(strict=True), train_coco)
    dev_images = read_manifest(args.dev_manifest.resolve(strict=True), dev_coco)
    if train_images.keys() & dev_images.keys():
        raise ValueError("Selector training and development manifests must have disjoint COCO image IDs")

    model, _ = attempt_load_one_weight(str(weights), device=device)
    if (model.yaml.get("scale") not in (None, "", "n") or model.model[-1].nc != len(categories)
            or getattr(model, "end2end", False)):
        raise ValueError("Expected the author's 80-class YOLOv12-N checkpoint with original detection head")
    p4, p5 = attention_modules(model, AAttn)
    model.fuse(verbose=False).to(device=device, dtype=dtype).eval().requires_grad_(False)
    original_args = model.args
    try:
        model.args = SimpleNamespace(**original_args)
        criterion = model.init_criterion()
    finally:
        model.args = original_args
    resize = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=False)
    train = collect_split("train", train_coco, train_images, model, p4, p5, criterion,
                          category_index, resize, device, dtype, args.loss_areas)
    dev = collect_split("dev", dev_coco, dev_images, model, p4, p5, criterion,
                        category_index, resize, device, dtype, args.loss_areas)

    with weights.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    provenance = {
        "commit": YOLOV12_COMMIT,
        "base_checkpoint_sha256": checkpoint_hash,
        "train_manifest": str(args.train_manifest.resolve()),
        "train_annotations": str(args.train_annotations.resolve()),
        "dev_manifest": str(args.dev_manifest.resolve()),
        "dev_annotations": str(args.dev_annotations.resolve()),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "forward_precision": str(dtype),
        "attention_backend": "flash_attn_func" if device.type == "cuda" and USE_FLASH_ATTN else "explicit PyTorch attention",
        "loss_gains": {key: original_args[key] for key in ("box", "cls", "dfl")},
    }
    train_selector(train, dev, args, device, out, provenance)
    print(f"Saved learned selector to {out / 'selector.pt'}", flush=True)


if __name__ == "__main__":
    main()
