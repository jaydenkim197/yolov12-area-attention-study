"""Separate trainable parameters and BatchNorm running statistics for G4."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

from evaluate_finetuned import read_untrained
from finetune_cross_area import file_hash, make_loader, run_epoch, state_hash
from run_cross_area import evaluate_coco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, required=True)
    parser.add_argument("--maxpool-pilot-summary", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--fine-evaluation", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--dev-annotations", type=Path, required=True)
    parser.add_argument("--recalibrate-bn", nargs=2, type=Path, metavar=("TRAIN_MANIFEST", "TRAIN_ANNOTATIONS"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()

    env, _ = read_untrained(args)
    training = json.loads((args.trained / "summary.json").read_text(encoding="utf-8"))
    recipe = training["recipe"]
    dev_split = training["splits"]["dev"]
    weights = Path(env["checkpoint"])
    trained_file = args.trained / "state_dict.pt"
    if (
        training["arm"] != "G4" or training["completed_epochs"] != 3
        or training["physical_gpu_index"] != args.device
        or file_hash(weights) != training["checkpoint_sha256"]
        or file_hash(trained_file) != training["state_dict_sha256"]
        or file_hash(args.dev_manifest) != dev_split["manifest_sha256"]
        or file_hash(args.dev_annotations) != dev_split["annotations_sha256"]
    ):
        raise ValueError("Checkpoint or development split differs from the G4 run")

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use a new or empty output directory")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    os.environ["YOLO_CONFIG_DIR"] = str(args.out.resolve() / "ultralytics-settings")
    repo = args.repo.resolve(strict=True)
    sys.path[:0] = [str(repo), str(args.helpers.resolve(strict=True))]

    import cv2
    import torch
    from area_oracle import read_manifest
    from fixed_area_experiment import attention_modules, verify_checkout, write_json
    from pycocotools.coco import COCO
    from ultralytics import YOLO
    from ultralytics.data.converter import coco80_to_coco91_class
    from ultralytics.nn.modules import block
    from ultralytics.utils import DEFAULT_CFG_DICT

    verify_checkout(repo)
    block.USE_FLASH_ATTN = False
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    if torch.cuda.get_device_name(device) != env["gpu"]:
        raise RuntimeError("Use the same RTX 3090 as the original pilot")

    initial_model = YOLO(str(weights), task="detect").model.float()
    initial = initial_model.state_dict()
    trained = torch.load(trained_file, map_location="cpu", weights_only=True)
    if state_hash(initial_model) != training["initial_state_sha256"] or initial.keys() != trained.keys():
        raise RuntimeError("Initial parameters or state layout differ from training")
    bn = {name: module for name, module in initial_model.named_modules()
          if isinstance(module, torch.nn.BatchNorm2d) and module.track_running_stats}
    bn_keys = {f"{name}.{buffer}" for name in bn
               for buffer in ("running_mean", "running_var", "num_batches_tracked")}
    if not bn_keys or not bn_keys <= initial.keys():
        raise RuntimeError("No BatchNorm running statistics found")
    counters = [int(trained[f"{name}.num_batches_tracked"] - initial[f"{name}.num_batches_tracked"])
                for name in bn]
    mean_shift = torch.cat([(trained[f"{name}.running_mean"] - initial[f"{name}.running_mean"]).abs()
                            / (initial[f"{name}.running_var"] + layer.eps).sqrt()
                            for name, layer in bn.items()])
    std_ratio = torch.cat([((trained[f"{name}.running_var"] + layer.eps)
                            / (initial[f"{name}.running_var"] + layer.eps)).sqrt()
                           for name, layer in bn.items()])
    param_names = [name for name, _ in initial_model.named_parameters()]
    updated = [name for name in param_names if not torch.equal(initial[name], trained[name])]

    train_args = SimpleNamespace(batch_size=recipe["batch_size"], workers=recipe["workers"])
    val_coco = COCO(env["annotations"])
    dev_coco = COCO(str(args.dev_annotations))
    dev_images = read_manifest(args.dev_manifest, dev_coco)
    if sorted(dev_images) != dev_split["image_ids"] or set(dev_images) & set(env["image_ids"]):
        raise RuntimeError("Development image IDs differ from the training run")
    categories = {category: i for i, category in enumerate(coco80_to_coco91_class())}
    dev_loader = make_loader(dev_coco, dev_images, categories, sorted(dev_images), train_args, torch)
    report = {
        "initial_state_sha256": training["initial_state_sha256"],
        "trained_state_dict_sha256": training["state_dict_sha256"],
        "physical_gpu_index": args.device,
        "dev_image_count": len(dev_images),
        "coco100_image_ids": env["image_ids"],
        "bn_layers": len(bn),
        "bn_batches_per_layer_added_range": [min(counters), max(counters)],
        "bn_abs_mean_change_over_initial_std_quantiles_50_90_99": torch.quantile(
            mean_shift, torch.tensor([0.5, 0.9, 0.99])).tolist(),
        "bn_final_to_initial_std_quantiles_10_50_90": torch.quantile(
            std_ratio, torch.tensor([0.1, 0.5, 0.9])).tolist(),
        "updated_parameter_tensors": len(updated),
        "total_parameter_tensors": len(param_names),
        "arms": [],
    }
    references = {
        "initial": args.pilot_summary.parent / "G4" / "val" / "predictions.json",
        "trained": args.fine_evaluation / "G4" / "val" / "predictions.json",
    }
    cases = (
        ("initial", initial, initial),
        ("trained", trained, trained),
        ("trained_weights_initial_bn", trained, initial),
        ("initial_weights_trained_bn", initial, trained),
    )
    if args.recalibrate_bn:
        manifest, annotations = args.recalibrate_bn
        train_split = training["splits"]["train"]
        if (file_hash(manifest) != train_split["manifest_sha256"]
                or file_hash(annotations) != train_split["annotations_sha256"]):
            raise ValueError("Use the original G4 training split to recalibrate BatchNorm")
        train_coco = COCO(str(annotations))
        train_images = read_manifest(manifest, train_coco)
        if sorted(train_images) != train_split["image_ids"] or set(train_images) & (set(dev_images) | set(env["image_ids"])):
            raise RuntimeError("Recalibration image IDs differ from the original training split")
        train_loader = make_loader(train_coco, train_images, categories, sorted(train_images), train_args, torch)
        report["bn_recalibration"] = {
            "image_count": len(train_images), "batch_size": train_args.batch_size,
            "image_order": "ascending COCO image ID",
            "method": "reset running stats, then cumulative batch mean and variance",
        }
        cases = (("initial_recalibrated_bn", initial, initial), ("trained_recalibrated_bn", trained, trained))
    for name, parameters, stats in cases:
        model = YOLO(str(weights), task="detect").model.float()
        model.load_state_dict({**parameters, **{key: stats[key] for key in bn_keys}}, strict=True)
        model = model.to(device).eval()
        attention_modules(model, block.AAttn)
        torch.backends.cudnn.deterministic = recipe["cudnn_deterministic"]
        if args.recalibrate_bn:
            layers = [model.get_submodule(key) for key in bn]
            for layer in layers:
                layer.reset_running_stats()
                layer.momentum = None
                layer.train()
            with torch.no_grad():
                for batch in train_loader:
                    image = batch["img"].to(device, non_blocking=True).float().div_(255)
                    model(image)
            model.eval()
            if any(int(layer.num_batches_tracked) != len(train_loader) for layer in layers):
                raise RuntimeError("BatchNorm layers did not see all recalibration batches")
            if any(not torch.equal(value.cpu(), parameters[key]) for key, value in model.named_parameters()):
                raise RuntimeError("A parameter changed during BatchNorm recalibration")
        original_args = model.args
        model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **recipe["loss_gains"]})
        loss, components, count = run_epoch(model, model.init_criterion(), dev_loader, device, torch)
        model.args = original_args
        if count != len(dev_images):
            raise RuntimeError("Development loss used an unexpected number of images")
        torch.backends.cudnn.deterministic = False
        model.fuse(verbose=False)
        metrics, predictions, prediction_file = evaluate_coco(
            model, Path(env["data"]), val_coco, env["image_ids"],
            args.out / name, args.device, env["validation_postprocess"],
        )
        pred_hash = file_hash(prediction_file)
        matched = pred_hash == file_hash(references[name]) if name in references else None
        if matched is False:
            raise RuntimeError(f"{name}: predictions differ from the archived G4 evaluation")
        report["arms"].append({
            "name": name, "metrics": metrics, "development_loss": loss, "loss_components": components,
            "prediction_count": predictions, "predictions_sha256": pred_hash,
            "archived_predictions_identical": matched,
        })
        write_json(args.out / "summary.json", report)
        print(f"Control {name}: mAP50-95={metrics['map']*100:.4f}%, dev_loss={loss:.6f}", flush=True)
        del model


if __name__ == "__main__":
    main()
