"""Fine-tune one Cross-Area Attention arm under a shared COCO train2017 recipe."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from run_cross_area import REPRESENTATIVES_PER_AREA, SIZE, WEIGHT_SHA


ARMS = {"G4": "none", "AvgPool": "avg", "MaxPool": "max", "SpatialAvgPool": "spatial_avg"}
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 5e-4
MAX_GRAD_NORM = 10.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, default=Path(__file__).resolve().parent.parent / "adaptive")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--dev-annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Physical GPU index in PCI_BUS_ID order")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on 16 train and 8 dev images")
    args = parser.parse_args()
    if not args.device.isdecimal() or min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("use one numeric CUDA index and positive epoch/batch sizes")
    return args


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state_hash(model, *, excluded=()):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name in excluded:
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def write_summary(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def make_loader(coco, images, category_index, order, args, torch):
    from area_oracle import load_image, prepare_batch
    from ultralytics.data.augment import LetterBox

    class DetectionImages(torch.utils.data.Dataset):
        def __init__(self):
            self.resize = LetterBox(new_shape=(SIZE, SIZE), auto=False)

        def __len__(self):
            return len(order)

        def __getitem__(self, position):
            image_id = order[position]
            metadata = coco.imgs[image_id]
            image = load_image(images[image_id], (metadata["height"], metadata["width"]))
            batch, _ = prepare_batch(
                image, coco.imgToAnns[image_id], category_index, self.resize,
                torch.device("cpu"), torch.float32,
            )
            # Keep worker shared-memory transfers in byte representation.
            batch["img"] = batch["img"].mul_(255).round_().to(torch.uint8)
            return batch

    def collate(rows):
        return {
            "img": torch.cat([row["img"] for row in rows]),
            "batch_idx": torch.cat([torch.full_like(row["batch_idx"], k) for k, row in enumerate(rows)]),
            "cls": torch.cat([row["cls"] for row in rows]),
            "bboxes": torch.cat([row["bboxes"] for row in rows]),
        }

    return torch.utils.data.DataLoader(
        DetectionImages(), batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=collate, pin_memory=True,
        **({"prefetch_factor": 1} if args.workers else {}),
    )


def run_epoch(model, criterion, loader, device, torch, optimizer=None, parameters=None, *, keep_eval=False):
    training = optimizer is not None
    model.train(training and not keep_eval)
    loss_sum = torch.zeros((), device=device)
    components_sum = torch.zeros(3, device=device)
    seen = 0
    with torch.set_grad_enabled(training):
        for cpu_batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in cpu_batch.items()}
            batch["img"] = batch["img"].float().div_(255)
            size = batch["img"].shape[0]
            if training:
                optimizer.zero_grad(set_to_none=True)
            features = model(batch["img"])
            if isinstance(features, tuple):
                features = features[1]
            if not isinstance(features, list) or len(features) != 3:
                raise RuntimeError("Expected the author's three raw detection feature maps")
            loss, components = criterion(features, batch)
            if training:
                (loss / size).backward()
                torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
            loss_sum += loss.detach()
            components_sum += components.detach() * size
            seen += size
    if not seen or not torch.isfinite(torch.cat((loss_sum.reshape(1), components_sum))).all().item():
        raise FloatingPointError("Empty split or non-finite detection loss")
    return float(loss_sum / seen), (components_sum / seen).tolist(), seen


def main():
    args = parse_args()
    repo = args.repo.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty output directory")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(out / "ultralytics-settings")
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    from fixed_area_experiment import YOLOV12_COMMIT, attention_modules, verify_checkout

    verify_checkout(repo)
    checkpoint_sha = file_hash(weights)
    if checkpoint_sha != WEIGHT_SHA:
        raise ValueError("The checkpoint must match the pinned YOLOv12-N turbo baseline")

    import cv2
    import torch
    import ultralytics
    from area_oracle import read_manifest
    from cross_area_attention import install_cross_area
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.nn.modules import block
    from ultralytics.utils import DEFAULT_CFG_DICT

    if Path(ultralytics.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError("The pinned author package was not imported")
    block.USE_FLASH_ATTN = False
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    if "RTX 3090" not in gpu:
        raise ValueError(f"Expected RTX 3090, got {gpu}")

    categories = coco80_to_coco91_class()
    category_index = {category: i for i, category in enumerate(categories)}
    train_coco, dev_coco = (COCO(str(path)) for path in (args.train_annotations, args.dev_annotations))
    if any(sorted(coco.cats) != categories for coco in (train_coco, dev_coco)):
        raise ValueError("The training/development annotations must contain the 80 official COCO categories")
    train_images = read_manifest(args.train_manifest, train_coco)
    dev_images = read_manifest(args.dev_manifest, dev_coco)
    if (len(train_images), len(dev_images)) != (2000, 500) or train_images.keys() & dev_images.keys():
        raise ValueError("Expected disjoint train2017 splits of 2,000 and 500 images")
    train_ids, dev_ids = sorted(train_images), sorted(dev_images)
    if args.smoke:
        train_ids, dev_ids = train_ids[:16], dev_ids[:8]
    epochs = 1 if args.smoke else args.epochs

    model = YOLO(str(weights), task="detect").model.to(device=device, dtype=torch.float32)
    head = model.model[-1]
    if head.nc != len(categories) or getattr(head, "end2end", False):
        raise ValueError("Expected the non-end-to-end COCO detection head")
    if not any(isinstance(layer, torch.nn.BatchNorm2d) for layer in model.modules()):
        raise ValueError("Fine-tuning requires the unfused checkpoint")
    p4, p5 = attention_modules(model, block.AAttn)
    initial_state_sha = state_hash(model)
    pooling = ARMS[args.arm]
    if pooling != "none":
        install_cross_area(p4, pooling)
    model.requires_grad_(True)
    head.dfl.requires_grad_(False)
    frozen = [name for name, value in model.named_parameters() if not value.requires_grad]
    if not frozen or any(".dfl." not in name for name in frozen):
        raise RuntimeError(f"Unexpected frozen parameters: {frozen}")
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    original_args = model.args
    checkpoint_args = original_args if isinstance(original_args, dict) else vars(original_args)
    try:
        model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **checkpoint_args})
        gains = {key: getattr(model.args, key) for key in ("box", "cls", "dfl")}
        criterion = model.init_criterion()
    finally:
        model.args = original_args

    def provenance(image_ids, manifest, annotations):
        return {
            "image_ids": image_ids,
            "manifest_sha256": file_hash(manifest),
            "annotations_sha256": file_hash(annotations),
        }

    summary = {
        "commit": YOLOV12_COMMIT,
        "checkpoint_sha256": checkpoint_sha,
        "initial_state_sha256": initial_state_sha,
        "arm": args.arm,
        "pooling": pooling,
        "representatives_per_area": REPRESENTATIVES_PER_AREA[pooling],
        "physical_gpu_index": args.device,
        "gpu": gpu,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "recipe": {
            "epochs": epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "workers": args.workers,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_gradient_norm": MAX_GRAD_NORM,
            "imgsz": SIZE,
            "preprocessing": "square letterbox, no random augmentation",
            "loss": f"{type(criterion).__name__}, batch loss divided by image count",
            "loss_gains": gains,
            "checkpoint_selection": "fixed final epoch",
            "precision": "FP32 (TF32 disabled)",
            "cudnn_deterministic": True,
            "flash_attention": False,
            "p4_areas": 4,
            "p5_areas": 1,
            "trainable_parameters": sum(value.numel() for value in parameters),
            "frozen_parameters": frozen,
            "smoke": args.smoke,
        },
        "splits": {
            "train": provenance(train_ids, args.train_manifest, args.train_annotations),
            "dev": provenance(dev_ids, args.dev_manifest, args.dev_annotations),
        },
        "history": [],
        "completed_epochs": 0,
    }
    summary_path = out / "summary.json"
    write_summary(summary_path, summary)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        order = train_ids.copy()
        random.Random(args.seed + epoch - 1).shuffle(order)
        order_hash = hashlib.sha256(json.dumps(order).encode("utf-8")).hexdigest()
        print(f"{args.arm} epoch {epoch}/{epochs}: training {len(order)} images", flush=True)
        train_loader = make_loader(train_coco, train_images, category_index, order, args, torch)
        train_loss, train_parts, train_seen = run_epoch(model, criterion, train_loader, device, torch, optimizer, parameters)
        print(f"{args.arm} epoch {epoch}/{epochs}: validating {len(dev_ids)} development images", flush=True)
        dev_loader = make_loader(dev_coco, dev_images, category_index, dev_ids, args, torch)
        dev_loss, dev_parts, dev_seen = run_epoch(model, criterion, dev_loader, device, torch)
        if train_seen != len(train_ids) or dev_seen != len(dev_ids):
            raise RuntimeError("Training or development image counts do not match the recipe")
        if any(module.area != 4 for module in p4) or any(module.area != 1 for module in p5):
            raise RuntimeError("P4/P5 area settings changed")
        summary["history"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
            "train_loss_components": train_parts,
            "dev_loss_components": dev_parts,
            "train_seen": train_seen,
            "dev_seen": dev_seen,
            "train_order_sha256": order_hash,
            "elapsed_seconds": perf_counter() - started,
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        })
        summary["completed_epochs"] = epoch
        write_summary(summary_path, summary)
        print(f"{args.arm} epoch {epoch}/{epochs}: train={train_loss:.6f}, dev={dev_loss:.6f}", flush=True)

    final_state_sha = state_hash(model)
    if final_state_sha == initial_state_sha:
        raise RuntimeError("Fine-tuning did not update the checkpoint state")
    final_state = out / "state_dict.pt"
    temp_state = final_state.with_suffix(".pt.tmp")
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}, temp_state)
    temp_state.replace(final_state)
    summary["final_state_sha256"] = final_state_sha
    summary["state_dict_sha256"] = file_hash(final_state)
    write_summary(summary_path, summary)
    print(f"{args.arm} saved {final_state.name}", flush=True)


if __name__ == "__main__":
    main()
