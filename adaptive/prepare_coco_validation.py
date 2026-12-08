"""Prepare COCO val2017 YAMLs or a small train2017 sample for YOLOv12.

Validation mode links an existing images/val2017 and uses the original
annotations/instances_val2017.json. It reuses complete YOLO labels if available.
Development mode reads the official annotation ZIP and downloads only selected
train2017 images. It writes image manifests, subset COCO annotations and YOLO labels.
"""

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


COCO_CATEGORY_IDS = tuple(
    category for category in range(1, 91)
    if category not in {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
)
VAL_COUNT = 5000
PILOT_COUNT = 100
DEV_COUNT = 500
TRAIN_COUNT = 118287
TRAIN_IMAGE_URL = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"


def link_files(source: Path, target: Path, names: list[str]) -> None:
    """Link the directory, falling back to same-volume hardlinks as needed."""
    if target.is_symlink():
        if target.resolve() == source:
            return
        raise FileExistsError(f"{target} already links to a different source")

    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            target.symlink_to(source, target_is_directory=True)
            return
        except OSError:
            target.mkdir(exist_ok=True)

    for name in names:
        original = source / name
        linked = target / name
        if linked.exists():
            if linked.samefile(original):
                continue
            raise FileExistsError(f"{linked} already exists and is not the source file")
        try:
            linked.hardlink_to(original)
        except OSError as error:
            raise OSError(
                f"Cannot link {original} into {target}. Use a filesystem that "
                "supports directory symlinks or choose an output on the source volume."
            ) from error


def read_annotations(coco_root: Path):
    annotation_path = coco_root / "annotations" / "instances_val2017.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = sorted_categories(data["categories"])
    images = {}
    image_dir = coco_root / "images" / "val2017"
    for image in data["images"]:
        image_id = image["id"]
        filename = f"{image_id:012d}.jpg"
        if (
            image_id in images
            or image["file_name"] != filename
            or min(image["width"], image["height"]) <= 0
        ):
            raise ValueError(f"Invalid or duplicate COCO image record for ID {image_id}")
        if not (image_dir / filename).is_file():
            raise FileNotFoundError(f"Missing COCO validation image: {image_dir / filename}")
        images[image_id] = image

    if len(images) != VAL_COUNT:
        raise ValueError(f"Expected all {VAL_COUNT} COCO val2017 images, got {len(images)}")

    return images, [item["name"] for item in categories], yolo_label_rows(images, data["annotations"])


def sorted_categories(categories):
    categories = sorted(categories, key=lambda item: item["id"])
    if tuple(item["id"] for item in categories) != COCO_CATEGORY_IDS:
        raise ValueError("Expected the 80 original COCO detection category IDs")
    return categories


def yolo_label_rows(images, annotations):
    class_index = {category: i for i, category in enumerate(COCO_CATEGORY_IDS)}
    rows = defaultdict(set)
    for annotation in annotations:
        if annotation.get("iscrowd"):
            continue
        image_id = annotation["image_id"]
        image = images[image_id]
        width, height = image["width"], image["height"]
        x, y, box_width, box_height = annotation["bbox"]
        if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
            raise ValueError(f"Non-finite COCO bbox for image ID {image_id}")
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + box_width), min(height, y + box_height)
        if right <= left or bottom <= top:
            continue

        cls = class_index[annotation["category_id"]]
        x_center = (left + right) / (2 * width)
        y_center = (top + bottom) / (2 * height)
        rows[image_id].add(
            f"{cls} {x_center:.8f} {y_center:.8f} "
            f"{(right - left) / width:.8f} {(bottom - top) / height:.8f}"
        )

    return rows


def write_yolo_labels(label_dir, image_ids, label_rows):
    if label_dir.is_symlink():
        raise FileExistsError(f"Expected an output directory, found a symlink: {label_dir}")
    label_dir.mkdir(parents=True, exist_ok=True)
    for image_id in image_ids:
        target = label_dir / f"{image_id:012d}.txt"
        if target.is_symlink() or (target.exists() and target.stat().st_nlink > 1):
            raise FileExistsError(f"Expected an output label, found a linked file: {target}")
        target.write_text(
            "".join(f"{row}\n" for row in sorted(label_rows.get(image_id, ()))),
            encoding="utf-8",
            newline="\n",
        )


def rank_image_ids(image_ids, seed):
    # Hash ranking is seed-dependent and reproducible across Python versions.
    return sorted(image_ids, key=lambda image_id: sha256(f"{seed}:{image_id}".encode("ascii")).digest())


def write_split(output, name, image_ids, image_dir, coco_root, names):
    manifest_dir = output / "coco" / name
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "val2017.txt"
    manifest.write_text(
        "".join(f"{(image_dir / f'{image_id:012d}.jpg').as_posix()}\n" for image_id in image_ids),
        encoding="utf-8",
        newline="\n",
    )
    (manifest_dir / "image_ids.txt").write_text(
        "".join(f"{image_id}\n" for image_id in image_ids), encoding="utf-8", newline="\n"
    )
    yaml_file = output / ("coco100.yaml" if name == "pilot" else "coco2017.yaml")
    yaml_file.write_text(
        f"path: {json.dumps(coco_root.as_posix(), ensure_ascii=False)}\n"
        "train: null\n"
        f"val: {json.dumps(manifest.as_posix(), ensure_ascii=False)}\n"
        f"names: {json.dumps(names, ensure_ascii=False)}\n",
        encoding="utf-8",
        newline="\n",
    )
    return yaml_file


def prepare(coco_root: Path, output: Path, seed: int) -> None:
    images, names, label_rows = read_annotations(coco_root)
    image_ids = sorted(images)
    source_images = (coco_root / "images" / "val2017").resolve(strict=True)
    source_labels = coco_root / "labels" / "val2017"
    label_names = [f"{image_id:012d}.txt" for image_id in image_ids]
    use_released_labels = source_labels.is_dir() and all(
        (label := source_labels / f"{image_id:012d}.txt").is_file()
        and label.stat().st_size > 0
        for image_id in label_rows
    )

    # The /images/ and /labels/ segments are used by the upstream label resolver.
    mode = "released" if use_released_labels else "converted"
    dataset_view = output / "coco" / mode
    image_dir = dataset_view / "images" / "val2017"
    label_dir = dataset_view / "labels" / "val2017"
    link_files(source_images, image_dir, [images[image_id]["file_name"] for image_id in image_ids])

    if use_released_labels:
        link_files(
            source_labels.resolve(strict=True), label_dir,
            [name for name in label_names if (source_labels / name).is_file()],
        )
    else:
        write_yolo_labels(label_dir, image_ids, label_rows)

    pilot_ids = sorted(rank_image_ids(image_ids, seed)[:PILOT_COUNT])
    pilot_yaml = write_split(output, "pilot", pilot_ids, image_dir, coco_root, names)
    full_yaml = write_split(output, "full", image_ids, image_dir, coco_root, names)
    print(f"Labels: {mode}")
    print(f"Pilot: {pilot_yaml} ({PILOT_COUNT} images, seed {seed})")
    print(f"Full:  {full_yaml} ({VAL_COUNT} images)")


def annotation_records(stream):
    """Read top-level array entries one at a time from the large official JSON."""
    decoder = json.JSONDecoder()
    buffer = ""
    index = 0
    chunk_size = 1024 * 1024

    def peek():
        nonlocal buffer, index
        while True:
            if index == len(buffer):
                buffer = stream.read(chunk_size)
                index = 0
                if not buffer:
                    raise ValueError("Unexpected end of COCO annotation JSON")
            if not buffer[index].isspace():
                return buffer[index]
            index += 1

    def take(*expected):
        nonlocal index
        token = peek()
        if token not in expected:
            raise ValueError(f"Expected {' or '.join(expected)} in COCO JSON, got {token!r}")
        index += 1
        return token

    def read_value():
        nonlocal buffer, index
        peek()
        while True:
            try:
                value, index = decoder.raw_decode(buffer, index)
                return value
            except json.JSONDecodeError:
                chunk = stream.read(chunk_size)
                if not chunk:
                    raise
                buffer = buffer[index:] + chunk
                index = 0

    take("{")
    while peek() != "}":
        key = read_value()
        take(":")
        if peek() == "[":
            take("[")
            if peek() == "]":
                take("]")
            else:
                while True:
                    yield key, read_value()
                    if take(",", "]") == "]":
                        break
        else:
            yield key, read_value()
        if take(",", "}") == "}":
            return
    take("}")


def read_train_sample(annotations_zip, seed, selector_train_count):
    images = {}
    annotations = []
    categories = []
    licenses = []
    info = {}
    ranked_ids = None

    with ZipFile(annotations_zip) as archive:
        member = archive.open("annotations/instances_train2017.json")
        with TextIOWrapper(member, encoding="utf-8") as stream:
            for section, record in annotation_records(stream):
                if section == "images":
                    image_id = record["id"]
                    if image_id in images or record["file_name"] != f"{image_id:012d}.jpg":
                        raise ValueError(f"Invalid or duplicate COCO train2017 image {image_id}")
                    images[image_id] = record
                elif section == "annotations":
                    if ranked_ids is None:
                        if len(images) != TRAIN_COUNT:
                            raise ValueError(f"Expected {TRAIN_COUNT} COCO train2017 images before annotations")
                        ranked_ids = rank_image_ids(images, seed)[: DEV_COUNT + selector_train_count]
                        images = {image_id: images[image_id] for image_id in ranked_ids}
                    if record["image_id"] in images:
                        annotations.append(record)
                elif section == "categories":
                    categories.append(record)
                elif section == "licenses":
                    licenses.append(record)
                elif section == "info":
                    info = record

    if ranked_ids is None:
        raise ValueError("The official train2017 member does not contain instance annotations")
    categories = sorted_categories(categories)
    return images, annotations, categories, info, licenses, ranked_ids


def download_image(target: Path) -> bool:
    if target.is_file():
        with target.open("rb") as existing:
            if existing.read(3) == b"\xff\xd8\xff":
                return False

    for attempt in range(3):
        try:
            with urlopen(TRAIN_IMAGE_URL + target.name, timeout=30) as response:
                size = response.headers.get("Content-Length")
                data = response.read()
                if not data.startswith(b"\xff\xd8\xff") or (size and len(data) != int(size)):
                    raise ValueError("response is not a complete JPEG")
            break
        except (OSError, HTTPException, ValueError) as error:
            if attempt == 2:
                raise OSError(f"Failed to download COCO {target.name}: {error}") from error
            time.sleep(2 ** attempt)

    temporary = NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(data)
        temporary_path.replace(target)
    finally:
        temporary_path.unlink(missing_ok=True)
    return True


def write_sample_split(split_dir, sample_ids, images, annotations, categories, info, licenses, image_dir, seed):
    split_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = sorted(sample_ids)
    ids_set = set(sample_ids)
    records = [
        {"id": image_id, "file_name": images[image_id]["file_name"],
         "path": (image_dir / images[image_id]["file_name"]).as_posix()}
        for image_id in sample_ids
    ]
    annotations = [item for item in annotations if item["image_id"] in ids_set]
    subset = {
        "info": info, "licenses": licenses, "categories": categories,
        "images": [images[image_id] for image_id in sample_ids],
        "annotations": annotations,
    }
    (split_dir / "images.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (split_dir / "image_ids.txt").write_text("".join(f"{image_id}\n" for image_id in sample_ids), encoding="utf-8")
    (split_dir / "instances_train2017.json").write_text(json.dumps(subset) + "\n", encoding="utf-8")
    (split_dir / "selection.json").write_text(
        json.dumps({"dataset": "train2017", "seed": seed, "count": len(sample_ids)}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{split_dir.name}: {split_dir / 'images.json'} ({len(sample_ids)} images, seed {seed})")


def prepare_dev(annotations_zip: Path, output: Path, seed: int, selector_train_count: int, workers: int) -> None:
    coco_output = output / "coco"
    for name in ("dev", "selector_train"):
        prior = coco_output / name / "selection.json"
        if prior.is_file() and json.loads(prior.read_text(encoding="utf-8"))["seed"] != seed:
            raise ValueError("Use a different --output for a different seed to preserve split membership")

    images, annotations, categories, info, licenses, ranked_ids = read_train_sample(
        annotations_zip, seed, selector_train_count
    )
    image_dir = coco_output / "sampled_train2017" / "images" / "train2017"
    image_dir.mkdir(parents=True, exist_ok=True)
    targets = [image_dir / images[image_id]["file_name"] for image_id in ranked_ids]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        downloaded = sum(executor.map(download_image, targets))

    label_dir = coco_output / "sampled_train2017" / "labels" / "train2017"
    write_yolo_labels(label_dir, ranked_ids, yolo_label_rows(images, annotations))
    write_sample_split(
        coco_output / "dev", ranked_ids[:DEV_COUNT], images, annotations, categories, info, licenses, image_dir, seed
    )
    if selector_train_count:
        write_sample_split(
            coco_output / "selector_train", ranked_ids[DEV_COUNT:], images, annotations, categories,
            info, licenses, image_dir, seed
        )

    print(f"Train2017 images downloaded: {downloaded}, reused: {len(targets) - downloaded}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", type=Path, help="Existing COCO dataset root for validation")
    parser.add_argument("--output", type=Path, required=True, help="Directory for prepared data and manifests")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--prepare-dev", action="store_true", help="Prepare a 500-image train2017 development sample")
    parser.add_argument("--annotations-zip", type=Path, help="Official annotations_trainval2017.zip")
    parser.add_argument(
        "--selector-train-count", type=int, choices=(0, 2000), default=0,
        help="Optionally prepare a disjoint 2,000-image selector-training sample",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=16, metavar="1-32")
    args = parser.parse_args()
    if args.prepare_dev and not args.annotations_zip:
        parser.error("--prepare-dev requires --annotations-zip")
    if not args.prepare_dev and not args.coco_root:
        parser.error("validation mode requires --coco-root")
    if not args.prepare_dev and (args.annotations_zip or args.selector_train_count):
        parser.error("--annotations-zip and --selector-train-count require --prepare-dev")
    try:
        output = args.output.resolve()
        if args.prepare_dev:
            prepare_dev(
                args.annotations_zip.resolve(strict=True), output,
                args.seed, args.selector_train_count, args.workers,
            )
        else:
            prepare(args.coco_root.resolve(strict=True), output, args.seed)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
