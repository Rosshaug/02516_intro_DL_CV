"""Extract Selective Search proposals for every image in the dataset."""

from __future__ import annotations

import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from data_utils import (
    DEFAULT_DATASET_ROOT,
    PROJECT_ROOT,
    add_common_arguments,
    discover_images,
    load_splits,
)


def _extract_one(task: tuple[str, int]) -> tuple[str, list[list[int]]]:
    image_path_string, max_side = task
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for Selective Search; activate the project "
            "virtual environment with opencv-contrib-python-headless installed."
        ) from exc

    image_path = Path(image_path_string)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    original_height, original_width = image.shape[:2]
    scale = min(1.0, max_side / max(original_width, original_height))
    resized_width = max(1, round(original_width * scale))
    resized_height = max(1, round(original_height * scale))
    resized = cv2.resize(image, (resized_width, resized_height))

    try:
        search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    except AttributeError as exc:
        raise RuntimeError(
            "This OpenCV build does not provide ximgproc Selective Search; "
            "install opencv-contrib-python-headless."
        ) from exc
    search.setBaseImage(resized)
    search.switchToSelectiveSearchFast()
    proposals = search.process()

    x_scale = original_width / resized_width
    y_scale = original_height / resized_height
    boxes: list[list[int]] = []
    for x, y, width, height in proposals:
        xmin = max(0, min(original_width, round(float(x) * x_scale)))
        ymin = max(0, min(original_height, round(float(y) * y_scale)))
        xmax = max(0, min(original_width, round(float(x + width) * x_scale)))
        ymax = max(0, min(original_height, round(float(y + height) * y_scale)))
        if xmax > xmin and ymax > ymin:
            boxes.append([xmin, ymin, xmax, ymax])
    return image_path.name, boxes


def extract_all(
    dataset_root: Path,
    output_path: Path,
    max_side: int,
    workers: int,
    splits_path: Path | None,
) -> dict[str, Any]:
    if max_side < 1:
        raise ValueError("--max_side must be at least 1")
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    image_names = discover_images(dataset_root)
    splits = load_splits(dataset_root, splits_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    proposals_by_image: dict[str, list[list[int]]] = {}
    tasks = [
        (str(dataset_root / "images" / image_name), max_side)
        for image_name in image_names
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_extract_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            image_name, boxes = future.result()
            proposals_by_image[image_name] = boxes
            if index % 25 == 0 or index == len(futures):
                print(f"Processed {index}/{len(futures)} images")

    payload = {
        "metadata": {
            "method": "selective_search_fast",
            "coordinate_format": "xyxy",
            "coordinate_space": "original_image_pixels",
            "max_side": max_side,
            "image_count": len(proposals_by_image),
            "split_counts": {key: len(value) for key, value in splits.items()},
        },
        "proposals": proposals_by_image,
    }
    with output_path.open("wb") as file:
        pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved proposals for {len(proposals_by_image)} images to {output_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--max_side", type=int, default=512)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "proposals.pkl",
    )
    args = parser.parse_args()
    extract_all(
        args.dataset_root,
        args.output,
        args.max_side,
        args.workers,
        args.splits_path,
    )


if __name__ == "__main__":
    main()
