"""Train only the new Cross-Area pooling scorers in the frozen detector."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
from types import SimpleNamespace

from finetune_cross_area import WEIGHT_DECAY, file_hash, make_loader, run_epoch, state_hash, write_summary
from run_cross_area import ATOL, RTOL, SIZE, WEIGHT_SHA, forward_tensors


LEARNING_RATE = 3e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "helpers", "weights", "pilot-summary", "train-manifest",
                 "train-annotations", "dev-manifest", "dev-annotations", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--smoke", action="store_true", help="Train on 16 images and validate on 8")
    args = parser.parse_args()
    if not args.device.isdecimal():
        parser.error("provide one numeric CUDA GPU index")

    repo = args.repo.resolve(strict=True)
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new or empty training output directory")
    args.batch_size = 8
    args.workers = 2
    seed = 42
    epochs = 1 if args.smoke else 3
    pilot = json.loads(args.pilot_summary.read_text(encoding="utf-8"))
    env = pilot["environment"]
    checkpoint_sha = file_hash(args.weights)
    if (checkpoint_sha != WEIGHT_SHA or env["checkpoint_sha256"] != checkpoint_sha
            or not pilot["parity"]["passed"] or env["physical_gpu_index"] != args.device):
        raise RuntimeError("Use the checkpoint and physical GPU from the verified COCO100 pilot")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    import cv2
    import torch
    import ultralytics
    from area_oracle import read_manifest
    from attention_pooling import install_attention_pooling
    from cross_area_attention import install_cross_area
    from fixed_area_experiment import YOLOV12_COMMIT, attention_modules, verify_checkout
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.nn.modules import block
    from ultralytics.utils import DEFAULT_CFG_DICT

    verify_checkout(repo)
    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics" or env["commit"] != YOLOV12_COMMIT:
        raise RuntimeError("Expected the pinned author checkout")
    block.USE_FLASH_ATTN = False
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    if gpu != env["gpu"] or "RTX 3090" not in gpu:
        raise RuntimeError("Expected the pilot RTX 3090")

    category_ids = coco80_to_coco91_class()
    categories = {category: i for i, category in enumerate(category_ids)}
    train_coco = COCO(str(args.train_annotations))
    dev_coco = COCO(str(args.dev_annotations))
    if any(sorted(coco.cats) != category_ids for coco in (train_coco, dev_coco)):
        raise RuntimeError("Expected 80 COCO categories in both partitions")
    train_images = read_manifest(args.train_manifest, train_coco)
    dev_images = read_manifest(args.dev_manifest, dev_coco)
    held_out = set(env["image_ids"])
    if ((len(train_images), len(dev_images), len(held_out)) != (2000, 500, 100)
            or train_images.keys() & dev_images.keys() or held_out & (train_images.keys() | dev_images.keys())):
        raise RuntimeError("Expected disjoint 2,000/500/100 image partitions")
    train_ids, dev_ids = sorted(train_images), sorted(dev_images)
    if args.smoke:
        train_ids, dev_ids = train_ids[:16], dev_ids[:8]

    model = YOLO(str(args.weights), task="detect").model.to(device=device, dtype=torch.float32).eval()
    if model.model[-1].nc != len(categories) or getattr(model.model[-1], "end2end", False):
        raise RuntimeError("Expected the stock COCO Detect head")
    p4, p5 = attention_modules(model, block.AAttn)
    initial_sha = state_hash(model)
    model.requires_grad_(False)
    install_cross_area(p4, "avg")
    parity_ids = dev_ids[:16]
    parity_loader = make_loader(dev_coco, dev_images, categories, parity_ids, args, torch)
    with torch.no_grad():
        samples = [batch["img"].to(device).float().div_(255) for batch in parity_loader]
        references = [forward_tensors(model(sample)) for sample in samples]
        parameters = install_attention_pooling(p4)
        if any(torch.count_nonzero(value).item() for value in parameters):
            raise RuntimeError("New score vectors must be initialized to zero")
        errors = []
        for sample, reference in zip(samples, references, strict=True):
            actual = forward_tensors(model(sample))
            for left, right in zip(reference, actual, strict=True):
                torch.testing.assert_close(left, right, rtol=RTOL, atol=ATOL)
                errors.append(float((left - right).abs().max()))
    parity = {"passed": True, "images": len(parity_ids), "image_ids": parity_ids,
              "rtol": RTOL, "atol": ATOL, "max_absolute_error": max(errors)}
    print(f"Zero-score AvgPool parity passed on {len(parity_ids)} images, max abs={max(errors):.7g}", flush=True)
    names = tuple(name for name, value in model.named_parameters() if value.requires_grad)
    if (len(names) != len(parameters) or len(names) != 4
            or any(not name.endswith(".pool_query") for name in names)
            or sum(value.numel() for value in parameters) != 256
            or state_hash(model, excluded=names) != initial_sha):
        raise RuntimeError("Expected only 256 new scorer weights and an unchanged detector")
    del samples, references, actual, reference, left, right

    original_args = model.args
    checkpoint_args = original_args if isinstance(original_args, dict) else vars(original_args)
    model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **checkpoint_args})
    criterion = model.init_criterion()
    gains = {key: getattr(model.args, key) for key in ("box", "cls", "dfl")}
    model.args = original_args
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    dev_loader = make_loader(dev_coco, dev_images, categories, dev_ids, args, torch)
    initial_loss, initial_components, seen = run_epoch(model, criterion, dev_loader, device, torch)
    if seen != len(dev_ids):
        raise RuntimeError("Initial development loss used the wrong split")

    def split_provenance(ids, manifest, annotations):
        return {"image_ids": ids, "manifest_sha256": file_hash(manifest), "annotations_sha256": file_hash(annotations)}

    summary = {
        "commit": YOLOV12_COMMIT, "checkpoint_sha256": checkpoint_sha, "gpu": gpu,
        "physical_gpu_index": args.device, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "recipe": {
            "epochs": epochs, "batch_size": args.batch_size, "seed": seed, "workers": args.workers,
            "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "precision": "FP32 (TF32 disabled)", "flash_attention": False, "imgsz": SIZE,
            "p4_areas": 4, "p5_areas": 1, "representatives_per_area": 1, "added_trainable_parameters": 256,
            "loss": type(criterion).__name__, "loss_gains": gains, "base_detector_eval_mode": True,
            "preprocessing": "square letterbox, no random augmentation",
            "checkpoint_selection": "minimum development loss among trained epochs", "smoke": args.smoke,
        },
        "parity": parity,
        "splits": {
            "train": split_provenance(train_ids, args.train_manifest, args.train_annotations),
            "dev": split_provenance(dev_ids, args.dev_manifest, args.dev_annotations),
        },
        "frozen_detector_state_sha256_before": initial_sha,
        "initial_dev_loss": initial_loss, "initial_dev_loss_components": initial_components,
        "completed_epochs": 0, "history": [],
    }
    summary_path = output / "summary.json"
    write_summary(summary_path, summary)
    best_loss = float("inf")
    best_state = None
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        order = train_ids.copy()
        random.Random(seed + epoch - 1).shuffle(order)
        loader = make_loader(train_coco, train_images, categories, order, args, torch)
        print(f"AttentionPool epoch {epoch}/{epochs}: training {len(order)} images", flush=True)
        train_loss, train_components, train_seen = run_epoch(
            model, criterion, loader, device, torch, optimizer, parameters, keep_eval=True,
        )
        dev_loss, dev_components, dev_seen = run_epoch(model, criterion, dev_loader, device, torch)
        frozen_sha = state_hash(model, excluded=names)
        norms = [float(value.detach().norm()) for value in parameters]
        if (frozen_sha != initial_sha or (train_seen, dev_seen) != (len(train_ids), len(dev_ids))
                or not all(norm > 0 for norm in norms)
                or any(module.area != 4 for module in p4) or any(module.area != 1 for module in p5)):
            raise RuntimeError("Frozen detector, score update, area settings, or image count validation failed")
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_state = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if name in names}
            summary["selected_epoch"] = epoch
        summary["history"].append({
            "epoch": epoch, "train_seen": train_seen, "dev_seen": dev_seen,
            "train_loss": train_loss, "dev_loss": dev_loss,
            "train_loss_components": train_components, "dev_loss_components": dev_components,
            "scorer_l2_norms": norms, "train_order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
            "elapsed_seconds": perf_counter() - started,
        })
        summary["frozen_detector_state_sha256_after"] = frozen_sha
        summary["completed_epochs"] = epoch
        write_summary(summary_path, summary)
        print(f"AttentionPool epoch {epoch}/{epochs}: train={train_loss:.7f}, dev={dev_loss:.7f}", flush=True)

    state_path = output / "pool_state.pt"
    temp_path = state_path.with_suffix(".pt.tmp")
    torch.save(best_state, temp_path)
    temp_path.replace(state_path)
    summary["pool_state_sha256"] = file_hash(state_path)
    write_summary(summary_path, summary)
    print(f"Selected epoch {summary['selected_epoch']} by development loss ({best_loss:.7f}; initial {initial_loss:.7f})", flush=True)


if __name__ == "__main__":
    main()
