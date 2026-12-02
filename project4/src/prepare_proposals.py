"""Label proposals as pothole, background, or ignored for detector training."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from data_utils import (
    DEFAULT_DATASET_ROOT,
    PROJECT_ROOT,
    add_common_arguments,
    load_annotations,
    load_splits,
)
from evaluate_proposals import iou_matrix


def prepare(
    dataset_root: Path,
    proposal_path: Path,
    output_path: Path,
    splits_path: Path | None,
    positive_iou: float,
    negative_iou: float,
) -> dict[str, Any]:
    if not 0 <= negative_iou < positive_iou <= 1:
        raise ValueError("Require 0 <= negative_iou < positive_iou <= 1")
    with proposal_path.open("rb") as file:
        payload = pickle.load(file)
    if payload.get("metadata", {}).get("coordinate_format") != "xyxy":
        raise ValueError(
            f"Expected xyxy proposal coordinates in {proposal_path}; "
            "re-run extraction"
        )
    proposals_by_image = payload["proposals"]
    annotations = load_annotations(dataset_root)
    splits = load_splits(dataset_root, splits_path)

    labeled: dict[str, list[dict[str, Any]]] = {}
    imbalance: dict[str, dict[str, Any]] = {}
    for split_name, image_names in splits.items():
        records: list[dict[str, Any]] = []
        positives = negatives = ignored = 0
        for image_name in image_names:
            if image_name not in proposals_by_image:
                raise ValueError(f"No proposals found for {image_name}")
            boxes = np.asarray(
                proposals_by_image[image_name], dtype=np.int32
            ).reshape(-1, 4)
            gt_boxes = np.asarray(
                annotations[image_name]["boxes"], dtype=np.float32
            ).reshape(-1, 4)
            overlaps = iou_matrix(boxes.astype(np.float32), gt_boxes)
            max_iou = (
                overlaps.max(axis=1)
                if len(gt_boxes)
                else np.zeros(len(boxes), dtype=np.float32)
            )
            labels = np.full(len(boxes), -1, dtype=np.int8)
            labels[max_iou >= positive_iou] = 1
            labels[max_iou < negative_iou] = 0
            selected = labels >= 0
            positives += int(np.count_nonzero(labels == 1))
            negatives += int(np.count_nonzero(labels == 0))
            ignored += int(np.count_nonzero(~selected))
            records.append(
                {
                    "image": image_name,
                    "boxes": boxes[selected],
                    "labels": labels[selected],
                    "proposal_indices": np.flatnonzero(selected).astype(np.int32),
                }
            )
        labeled[split_name] = records
        imbalance[split_name] = {
            "positive": positives,
            "background": negatives,
            "ignored": ignored,
            "background_to_positive": (
                negatives / positives if positives else None
            ),
            "positive_fraction_of_labeled": (
                positives / (positives + negatives)
                if positives + negatives
                else 0.0
            ),
        }
        print(
            f"{split_name}: positive={positives}, background={negatives}, "
            f"ignored={ignored}, background/positive="
            f"{imbalance[split_name]['background_to_positive']}"
        )

    output = {
        "metadata": {
            "coordinate_format": "xyxy",
            "coordinate_space": "original_image_pixels",
            "positive_iou": positive_iou,
            "negative_iou": negative_iou,
            "ignored_label": -1,
            "classes": {"background": 0, "pothole": 1},
            "class_imbalance": imbalance,
        },
        "splits": labeled,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        pickle.dump(output, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved labeled proposals to {output_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--proposals",
        type=Path,
        default=PROJECT_ROOT / "results" / "proposals.pkl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "labeled_proposals.pkl",
    )
    parser.add_argument("--positive_iou", type=float, default=0.5)
    parser.add_argument("--negative_iou", type=float, default=0.3)
    args = parser.parse_args()
    prepare(
        args.dataset_root,
        args.proposals,
        args.output,
        args.splits_path,
        args.positive_iou,
        args.negative_iou,
    )


if __name__ == "__main__":
    main()
