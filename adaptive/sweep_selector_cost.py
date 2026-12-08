"""Reuse frozen-detector loss/feature caches to compare latency penalties on dev only."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

from fixed_area_experiment import YOLOV12_COMMIT, write_json
from train_area_selector import FEATURE_COUNT, train_selector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-run", type=Path, required=True)
    p.add_argument("--profile-run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0, .25, .5, 1, 2, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = p.parse_args()
    if any(not math.isfinite(x) or x < 0 for x in a.lambdas) or len(set(a.lambdas)) != len(a.lambdas):
        p.error("Lambdas must be distinct finite nonnegative values")
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Seeds must be distinct")
    import torch
    source = json.loads((a.cache_run / "summary.json").read_text())
    profile = json.loads((a.profile_run / "timing_summary.json").read_text())
    if (source["commit"] != YOLOV12_COMMIT or profile["author_commit"] != YOLOV12_COMMIT
            or source["base_checkpoint_sha256"] != profile["checkpoint_sha256"]
            or source["forward_precision"] != "torch.float32" or profile["precision"] != "fp32"
            or source["device"] != profile["gpu"]):
        raise ValueError("Cache and timing provenance mismatch")
    if Path(profile["source"]).resolve() != Path(source["dev_manifest"]).resolve():
        raise ValueError("Generate tuning costs on the development manifest, not val2017")
    areas = source["areas"]
    loss_areas = source["loss_areas"]
    costs = {int(k): float(v) for k, v in json.loads((a.profile_run / "area_costs.json").read_text()).items()}
    if any(k not in costs or not math.isfinite(costs[k]) or costs[k] <= 0 for k in loss_areas):
        raise ValueError("Invalid measured costs")
    datasets = []
    for name in ("train", "dev"):
        data = torch.load(a.cache_run / f"{name}_cache.pt", map_location="cpu", weights_only=True)
        n = len(data["image_ids"])
        if (data["loss_areas"] != loss_areas or len(set(data["image_ids"])) != n
                or data["features"].shape != (n, FEATURE_COUNT)
                or data["losses"].shape != (n, len(loss_areas))
                or not torch.isfinite(data["features"]).all() or not torch.isfinite(data["losses"]).all()):
            raise ValueError(f"Invalid {name} cache")
        datasets.append(data)
    train, dev = datasets
    if set(train["image_ids"]) & set(dev["image_ids"]):
        raise ValueError("Train/dev overlap")
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise ValueError("Use a new or empty output directory")
    # Small MLP runs on CPU; detector-derived FP32 features and losses stay frozen.
    device = torch.device("cpu")
    provenance = {k: source[k] for k in ("commit", "base_checkpoint_sha256", "forward_precision",
                  "attention_backend", "loss_gains", "train_manifest", "dev_manifest",
                  "train_annotations", "dev_annotations", "device", "torch")}
    provenance["selector_training_device"] = "cpu"
    provenance["profile_run"] = str(a.profile_run.resolve())
    ref_loss = train["losses"][:, loss_areas.index(4)].mean().item()
    results = []
    for weight in a.lambdas:
        for seed in a.seeds:
            torch.manual_seed(seed)
            out = a.out / f"lambda-{weight:g}-seed-{seed}"
            out.mkdir()
            args = SimpleNamespace(areas=areas, loss_areas=loss_areas, costs=costs,
                                   lambda_weight=weight, seed=seed, batch_size=128,
                                   epochs=20, half=False)
            train_selector(train, dev, args, device, out, provenance)
            summary = json.loads((out / "summary.json").read_text())
            best = summary["best"]
            counts = summary["dev_target_area_counts"]
            fixed_cost = dev["losses"][:, loss_areas.index(4)].mean().item() / ref_loss + weight
            results.append({"lambda": weight, "seed": seed, "checkpoint": str(out / "selector.pt"),
                            "dev_route_accuracy": best["dev_route_accuracy"],
                            "dev_majority_accuracy": max(counts.values()) / len(dev["image_ids"]),
                            "dev_native_loss": best["dev_selected_mean_native_loss"],
                            "dev_estimated_forward_ms": best["dev_estimated_forward_ms"],
                            "dev_cost_minus_G4": best["dev_selected_mean_cost"] - fixed_cost,
                            "dev_cost_regret_vs_oracle": best["dev_selected_mean_cost"] - summary["dev_oracle_mean_cost"],
                            "dev_selected_area_counts": best["dev_selected_area_counts"]})
    write_json(a.out / "sweep.json", {"results": results,
        "scope": "Development-only; costs are fixed route p50 estimates, exclude selector overhead. Do not rank across different lambda by raw objective. Choose a policy on dev before final val2017 evaluation."})


if __name__ == "__main__":
    main()
