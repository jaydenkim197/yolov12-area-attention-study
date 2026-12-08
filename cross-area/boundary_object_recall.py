"""Stratify standard COCO bbox matches by original P4 area-boundary crossing."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import csv
from functools import partial
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path


AREAS = 4
MAX_DETECTIONS = 100
GROUPS = ("all", "boundary", "non_boundary")
SIZES = ("all", "small", "medium", "large")


def area_boundaries(imgsz):
    return [imgsz * index / AREAS for index in range(1, AREAS)]


def crosses_boundary(bbox, image, imgsz):
    """Use the pinned YOLODataset validation resize, then its centered LetterBox."""
    height, width = image["height"], image["width"]
    resize = imgsz / max(height, width)
    resized_h = min(math.ceil(height * resize), imgsz)
    resized_w = min(math.ceil(width * resize), imgsz)
    box_scale = min(imgsz / resized_h, imgsz / resized_w, 1.0)
    padded_top = round((imgsz - round(resized_h * box_scale)) / 2 - 0.1)
    y_gain = resized_h / height * box_scale
    _, y, _, box_h = bbox
    top = min(height, max(0, y)) * y_gain + padded_top
    bottom = min(height, max(0, y + box_h)) * y_gain + padded_top
    return any(top < edge < bottom for edge in area_boundaries(imgsz))


def object_size(area):
    if area < 32 ** 2:
        return "small"
    if area < 96 ** 2:
        return "medium"
    return "large"


def prepare_groups(coco, image_ids, imgsz):
    annotations = coco.loadAnns(coco.getAnnIds(imgIds=image_ids))
    groups = {}
    crowd_count = 0
    for ann in annotations:
        if ann["iscrowd"]:
            crowd_count += 1
            continue
        image = coco.imgs[ann["image_id"]]
        boundary = crosses_boundary(ann["bbox"], image, imgsz)
        groups[ann["id"]] = ("boundary" if boundary else "non_boundary", object_size(ann["area"]))
    return groups, crowd_count


def evaluate_matches(coco, predictions, image_ids, groups):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(io.StringIO()):
        if predictions:
            detections = coco.loadRes(predictions)
        else:
            detections = COCO()
            detections.dataset = {"images": coco.loadImgs(image_ids), "categories": coco.loadCats(coco.getCatIds())}
            detections.createIndex()
        evaluator = COCOeval(coco, detections, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.params.maxDets = [MAX_DETECTIONS]
        evaluator.params.areaRng = [evaluator.params.areaRng[0]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.evaluate()

    thresholds = [round(float(value), 2) for value in evaluator.params.iouThrs]
    matched = {group: {size: np.zeros(len(thresholds), dtype=int) for size in SIZES} for group in GROUPS}
    counts = {group: {size: 0 for size in SIZES} for group in GROUPS}
    seen = set()
    for row in evaluator.evalImgs:
        if row is None:
            continue
        for column, (annotation_id, ignore) in enumerate(zip(row["gtIds"], row["gtIgnore"], strict=True)):
            if ignore:
                continue
            if annotation_id not in groups or annotation_id in seen:
                raise RuntimeError(f"Unexpected eligible COCO target {annotation_id}")
            seen.add(annotation_id)
            group, size = groups[annotation_id]
            detected = row["gtMatches"][:, column] > 0
            for group_name in ("all", group):
                for size_name in ("all", size):
                    matched[group_name][size_name] += detected
                    counts[group_name][size_name] += 1
    if seen != groups.keys():
        raise RuntimeError("COCO matching and the noncrowd stratification disagree on eligible IDs")

    first, third = thresholds.index(0.5), thresholds.index(0.75)
    results = {}
    for group in GROUPS:
        results[group] = {}
        for size in SIZES:
            tp = matched[group][size]
            total = counts[group][size]
            results[group][size] = {
                "gt": total,
                "matched_by_iou": tp.tolist(),
                "recall50": float(tp[first] / total) if total else None,
                "recall75": float(tp[third] / total) if total else None,
                "mean_recall50_95": float(tp.mean() / total) if total else None,
            }
    return thresholds, results


def write_reports(output, report):
    (output / "boundary_recall.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    with (output / "boundary_recall.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "cohort", "size", "ground_truth", "matched_at_50", "matched_at_75",
                         "recall50", "recall75", "mean_recall50_95"))
        i50, i75 = (report["iou_thresholds"].index(value) for value in (0.5, 0.75))
        for arm in report["arms"]:
            for group in GROUPS:
                for size in SIZES:
                    row = arm["groups"][group][size]
                    writer.writerow((arm["name"], group, size, row["gt"], row["matched_by_iou"][i50],
                                     row["matched_by_iou"][i75], row["recall50"], row["recall75"],
                                     row["mean_recall50_95"]))

    def percent(value):
        return "—" if value is None else f"{100 * value:.4f}%"

    lines = [
        "# Boundary Object Recall",
        "",
        "COCO의 클래스별 매칭을 전체 평가 세트에 한 번 적용한 뒤, 매칭된 GT를 경계 여부와 "
        "COCO annotation 면적에 따라 집계했습니다.",
        "Recall은 Crowd를 제외한 해당 그룹의 검출된 GT 수를 전체 GT 수로 나눈 값입니다.",
        "",
        "| 모델 | 경계 여부 | 크기 | GT | TP@0.50 | Recall@0.50 | Recall@0.75 | Mean Recall@0.50–0.95 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm in report["arms"]:
        for group in ("boundary", "non_boundary"):
            for size in SIZES:
                row = arm["groups"][group][size]
                values = (arm["name"], group, size, str(row["gt"]), str(row["matched_by_iou"][i50]),
                          percent(row["recall50"]), percent(row["recall75"]), percent(row["mean_recall50_95"]))
                lines.append("| " + " | ".join(values) + " |")
    lines.extend(("", "[원본 지표와 평가 조건](boundary_recall.json)", ""))
    (output / "boundary_recall.md").write_text("\n".join(lines), encoding="utf-8")


def load_targets(annotations, image_ids, imgsz):
    from pycocotools.coco import COCO

    with redirect_stdout(io.StringIO()):
        coco = COCO(str(annotations))
    if not set(image_ids) <= coco.imgs.keys():
        raise ValueError("Some evaluated image IDs are missing from COCO annotations")
    groups, crowd_count = prepare_groups(coco, image_ids, imgsz)
    return coco, groups, crowd_count


def score_archive(archive, coco, image_ids, groups):
    base, arm = archive
    prediction_path = base / arm["predictions"]
    file_bytes = prediction_path.read_bytes()
    sha256 = hashlib.sha256(file_bytes).hexdigest()
    if arm.get("predictions_sha256", sha256) != sha256:
        raise ValueError(f"Prediction file differs from the archived hash for {arm['name']}")
    predictions = json.loads(file_bytes)
    del file_bytes
    selected_ids = set(image_ids)
    if (
        len(predictions) != arm.get("prediction_count", len(predictions))
        or any(row["image_id"] not in selected_ids or row["category_id"] not in coco.cats for row in predictions)
    ):
        raise ValueError(f"Predictions do not match the archived evaluation for {arm['name']}")
    thresholds, metrics = evaluate_matches(coco, predictions, image_ids, groups)
    return thresholds, {"name": arm["name"], "predictions_sha256": sha256, "groups": metrics}


def score_archive_from_disk(archive, annotations, image_ids, imgsz):
    coco, groups, _ = load_targets(annotations, image_ids, imgsz)
    return score_archive(archive, coco, image_ids, groups)


def score_archives(models, coco, groups, annotations, image_ids, imgsz, workers):
    if workers == 1:
        for archive in models:
            yield score_archive(archive, coco, image_ids, groups)
        return

    score = partial(score_archive_from_disk, annotations=annotations, image_ids=image_ids, imgsz=imgsz)
    with ProcessPoolExecutor(max_workers=min(workers, len(models)), mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(score, models)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, help="Optional matched COCO100 AttentionPool summary")
    parser.add_argument("--annotations", type=Path, help="Override the COCO annotation path in an archived summary")
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU processes for per-model COCO matching")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    source = json.loads(args.summary.read_text(encoding="utf-8"))
    env = source["environment"]
    image_ids = env["image_ids"]
    imgsz = env["imgsz"]
    if not image_ids or len(set(image_ids)) != len(image_ids) or imgsz <= 0 or imgsz % AREAS:
        raise ValueError("The summary must identify unique evaluated images and an evenly divisible square input")
    models = [(args.summary.parent, arm) for arm in source["arms"]]
    if args.reference_summary:
        reference = json.loads(args.reference_summary.read_text(encoding="utf-8"))
        same = ("imgsz", "checkpoint_sha256", "validation_postprocess")
        if set(reference["environment"]["image_ids"]) != set(image_ids) or any(
            reference["environment"][key] != env[key] for key in same
        ):
            raise ValueError("AttentionPool reference uses a different image set, checkpoint, or evaluation protocol")
        models.extend((args.reference_summary.parent, arm) for arm in reference["arms"] if arm["name"] == "AttentionPool")
        if not any(arm["name"] == "AttentionPool" for _, arm in models):
            raise ValueError("The reference summary must contain AttentionPool")
    if not models or len({arm["name"] for _, arm in models}) != len(models):
        raise ValueError("Evaluation summaries must contain distinct model names")

    annotations = args.annotations or Path(env["annotations"])
    coco, groups, crowd_count = load_targets(annotations, image_ids, imgsz)
    report = {
        "summary": str(args.summary),
        "reference_summary": str(args.reference_summary) if args.reference_summary else None,
        "annotations": str(annotations),
        "definition": {
            "imgsz": imgsz, "p4_areas": AREAS, "input_boundary_rows": area_boundaries(imgsz),
            "bbox_geometry": "clipped official COCO bbox, pinned validator ceil resize and centered LetterBox",
            "subset": "strict interior crossing of at least one horizontal P4 area boundary",
            "matching": "standard COCO bbox matching once per model over all GT, before stratification",
            "max_dets_per_image_and_category": MAX_DETECTIONS,
            "aggregation": "micro recall per group, equally averaged over IoU thresholds for mean recall",
            "size_rule": "source COCO annotation area, small < 32^2, medium < 96^2, large >= 96^2",
        },
        "dataset": {
            "image_ids": image_ids, "ignored_crowd_gt": crowd_count, "noncrowd_gt": len(groups),
            "boundary_gt": sum(group == "boundary" for group, _ in groups.values()),
            "non_boundary_gt": sum(group == "non_boundary" for group, _ in groups.values()),
        },
        "arms": [],
    }
    for thresholds, arm in score_archives(models, coco, groups, annotations, image_ids, imgsz, args.workers):
        report["iou_thresholds"] = thresholds
        report["arms"].append(arm)
        edge = arm["groups"]["boundary"]["all"]
        matched = edge["matched_by_iou"][thresholds.index(0.5)]
        print(f"{arm['name']}: boundary Recall@0.50 {matched}/{edge['gt']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_reports(args.out, report)


if __name__ == "__main__":
    main()
