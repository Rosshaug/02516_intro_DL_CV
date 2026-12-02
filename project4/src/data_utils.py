"""Dataset parsing, deterministic splits, and dataset statistics."""

from __future__ import annotations

import argparse
import json
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image
from sklearn.model_selection import train_test_split

DEFAULT_DATASET_ROOT = Path("/dtu/datasets1/02516/potholes")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def discover_images(dataset_root: Path) -> list[str]:
    """Return image filenames, sorted deterministically."""
    return [image_name for image_name, _ in discover_pairs(dataset_root)]


def discover_pairs(dataset_root: Path) -> list[tuple[str, Path]]:
    """Return sorted (image filename, matching PascalVOC XML path) pairs."""
    image_dir = dataset_root / "images"
    annotation_dir = dataset_root / "annotations"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")

    image_paths = sorted(
        (
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name,
    )
    annotation_paths = {
        path.stem: path for path in annotation_dir.glob("*.xml") if path.is_file()
    }
    image_stems = {path.stem for path in image_paths}
    missing = image_stems - annotation_paths.keys()
    extra = annotation_paths.keys() - image_stems
    if missing or extra:
        raise ValueError(
            "Image/annotation pairs do not match: "
            f"{len(missing)} images missing XML, {len(extra)} XMLs missing images"
        )
    return [
        (image_path.name, annotation_paths[image_path.stem])
        for image_path in image_paths
    ]


def parse_annotation(xml_path: Path) -> dict[str, Any]:
    """Parse PascalVOC objects into xyxy boxes and class labels."""
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename") or f"{xml_path.stem}.png"
    boxes: list[list[int]] = []
    labels: list[str] = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Missing bndbox in {xml_path}")
        try:
            coords = [
                int(box.findtext(key))
                for key in ("xmin", "ymin", "xmax", "ymax")
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid bounding box in {xml_path}") from exc
        boxes.append(coords)
        labels.append((obj.findtext("name") or "unknown").strip().lower())

    return {"filename": filename, "boxes": boxes, "labels": labels}


def load_annotations(dataset_root: Path) -> dict[str, dict[str, Any]]:
    """Load annotations keyed by image filename."""
    annotation_dir = dataset_root / "annotations"
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")
    annotations: dict[str, dict[str, Any]] = {}
    for xml_path in sorted(annotation_dir.glob("*.xml")):
        annotation = parse_annotation(xml_path)
        image_name = Path(annotation["filename"]).name
        if image_name in annotations:
            raise ValueError(f"Duplicate annotation for {image_name}")
        annotations[image_name] = annotation
    return annotations


def _canonicalize_names(values: Any, image_names: list[str], key: str) -> list[str]:
    if not isinstance(values, list) or not all(
        isinstance(value, (str, Path)) for value in values
    ):
        raise ValueError(f"Split '{key}' must be a list of image filenames")
    by_name = {name: name for name in image_names}
    by_stem = {Path(name).stem: name for name in image_names}
    normalized: list[str] = []
    for value in values:
        name = Path(str(value)).name
        canonical = by_name.get(name) or by_stem.get(Path(name).stem)
        if canonical is None:
            raise ValueError(f"Unknown image '{value}' in split '{key}'")
        normalized.append(canonical)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"Duplicate filenames in split '{key}'")
    return normalized


def _validate_partition(
    splits: dict[str, list[str]], image_names: list[str], source: str
) -> None:
    sets = {key: set(value) for key, value in splits.items()}
    split_names = list(sets)
    for index, name in enumerate(split_names):
        for other in split_names[index + 1 :]:
            overlap = sets[name] & sets[other]
            if overlap:
                raise ValueError(
                    f"Image appears in both {name} and {other} splits from "
                    f"{source}: {sorted(overlap)[:5]}"
                )
    assigned = set().union(*sets.values())
    missing = set(image_names) - assigned
    if missing:
        raise ValueError(
            f"Split file {source} does not include {len(missing)} dataset images "
            f"(e.g. {sorted(missing)[:5]})"
        )


def load_splits(
    dataset_root: Path,
    splits_path: Path | None = None,
) -> dict[str, list[str]]:
    """Load a saved split, or make the TA's seeded two-stage split and save it."""
    pairs = discover_pairs(dataset_root)
    image_names = [image_name for image_name, _ in pairs]
    saved_path = splits_path or PROJECT_ROOT / "splits.json"
    if saved_path.is_file():
        data = json.loads(saved_path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {saved_path}")
        splits = {
            key: _canonicalize_names(data.get(key), image_names, key)
            for key in ("train", "val", "test")
        }
        _validate_partition(splits, image_names, str(saved_path))
        return splits

    if splits_path is not None:
        warnings.warn(
            f"Split file not found at {splits_path}; generating the deterministic "
            "90/10 then 80/20 split.",
            stacklevel=2,
        )
    train_val_pairs, test_pairs = train_test_split(
        pairs,
        test_size=0.1,
        random_state=SPLIT_SEED,
    )
    train_pairs, val_pairs = train_test_split(
        train_val_pairs,
        test_size=0.2,
        random_state=SPLIT_SEED,
    )
    splits = {
        "train": [image_name for image_name, _ in train_pairs],
        "val": [image_name for image_name, _ in val_pairs],
        "test": [image_name for image_name, _ in test_pairs],
    }
    _validate_partition(splits, image_names, "generated TA split")
    saved_path = PROJECT_ROOT / "splits.json"
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.write_text(
        json.dumps(
            {
                "strategy": "sklearn_train_test_split_90_10_then_80_20",
                "random_state": SPLIT_SEED,
                "test_size": 0.1,
                "validation_size": 0.2,
                **splits,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved deterministic train/val/test split to {saved_path}")
    return splits


def print_dataset_statistics(
    dataset_root: Path, splits: dict[str, list[str]]
) -> None:
    annotations = load_annotations(dataset_root)
    print("Dataset statistics")
    for split_name, image_names in splits.items():
        object_counts: list[int] = []
        sizes: Counter[tuple[int, int]] = Counter()
        areas: list[int] = []
        for image_name in image_names:
            image_path = dataset_root / "images" / image_name
            annotation = annotations[image_name]
            with Image.open(image_path) as image:
                sizes[image.size] += 1
            object_counts.append(len(annotation["boxes"]))
            for xmin, ymin, xmax, ymax in annotation["boxes"]:
                areas.append(max(0, xmax - xmin) * max(0, ymax - ymin))

        mean_objects = sum(object_counts) / max(1, len(object_counts))
        sorted_areas = sorted(areas)
        median_area = sorted_areas[len(sorted_areas) // 2] if sorted_areas else 0
        mean_area = sum(areas) / max(1, len(areas))
        p90_area = (
            sorted_areas[min(int(0.9 * len(sorted_areas)), len(sorted_areas) - 1)]
            if sorted_areas
            else 0
        )
        print(
            f"  {split_name}: {len(image_names)} images, "
            f"{sum(object_counts)} potholes; potholes/image "
            f"min={min(object_counts, default=0)}, "
            f"mean={mean_objects:.2f}, max={max(object_counts, default=0)}"
        )
        print(
            f"    image sizes: {len(sizes)} unique; "
            f"most common={sizes.most_common(5)}"
        )
        print(
            f"    bbox areas (pixels^2): count={len(areas)}, "
            f"min={min(areas, default=0)}, mean={mean_area:.1f}, "
            f"median={median_area}, p90={p90_area}, max={max(areas, default=0)}"
        )


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset_root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root containing images/ and annotations/.",
    )
    parser.add_argument(
        "--splits_path",
        type=Path,
        default=None,
        help="Optional path to a previously saved train/val/test splits.json.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    splits = load_splits(args.dataset_root, args.splits_path)
    print_dataset_statistics(args.dataset_root, splits)


if __name__ == "__main__":
    main()
