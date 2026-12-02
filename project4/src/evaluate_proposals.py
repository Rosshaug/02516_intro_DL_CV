"""Evaluate Selective Search proposals with recall and MABO metrics."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from data_utils import (
    DEFAULT_DATASET_ROOT,
    PROJECT_ROOT,
    add_common_arguments,
    load_annotations,
    load_splits,
)

PROPOSAL_COUNTS = [50, 100, 200, 500, 1000, 1500, 2000]
IOU_THRESHOLDS = [0.5, 0.7]


def iou_matrix(
    proposals: np.ndarray, ground_truth: np.ndarray
) -> np.ndarray:
    """Return IoUs for xyxy boxes, with shape [num_proposals, num_gt]."""
    if proposals.size == 0 or ground_truth.size == 0:
        return np.zeros((len(proposals), len(ground_truth)), dtype=np.float32)
    left_top = np.maximum(proposals[:, None, :2], ground_truth[None, :, :2])
    right_bottom = np.minimum(proposals[:, None, 2:], ground_truth[None, :, 2:])
    intersection_size = np.maximum(right_bottom - left_top, 0)
    intersection = intersection_size[..., 0] * intersection_size[..., 1]
    proposal_area = np.prod(
        np.maximum(proposals[:, 2:] - proposals[:, :2], 0), axis=1
    )
    gt_area = np.prod(
        np.maximum(ground_truth[:, 2:] - ground_truth[:, :2], 0), axis=1
    )
    union = proposal_area[:, None] + gt_area[None, :] - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection, dtype=np.float32),
        where=union > 0,
    )


def _load_proposals(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        payload = pickle.load(file)
    if "proposals" not in payload:
        raise ValueError(f"Proposal file has no 'proposals' key: {path}")
    if payload.get("metadata", {}).get("coordinate_format") != "xyxy":
        raise ValueError(
            f"Expected xyxy proposal coordinates in {path}; re-run extraction"
        )
    return payload["proposals"]


def _save_plots(
    metrics: dict[str, Any],
    dataset_root: Path,
    splits: dict[str, list[str]],
    annotations: dict[str, Any],
    proposals_by_image: dict[str, list[list[int]]],
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    ks = metrics["proposal_counts"]

    figure, axis = plt.subplots(figsize=(7, 5))
    for threshold in IOU_THRESHOLDS:
        values = metrics["recall"][str(threshold)]
        axis.plot(ks, values, marker="o", label=f"IoU ≥ {threshold:.1f}")
    axis.set(xlabel="Number of proposals (K)", ylabel="Recall", ylim=(0, 1.02))
    axis.set_xscale("log")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures_dir / "recall_vs_k.png", dpi=200)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(ks, metrics["mabo"], marker="o", color="tab:purple")
    axis.set(xlabel="Number of proposals (K)", ylabel="MABO", ylim=(0, 1.02))
    axis.set_xscale("log")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(figures_dir / "mabo_vs_k.png", dpi=200)
    plt.close(figure)

    example_name = next(
        (
            name
            for name in splits["train"]
            if annotations[name]["boxes"] and proposals_by_image.get(name)
        ),
        None,
    )
    if example_name is None:
        raise ValueError("No training image has both ground-truth and proposals")
    gt_boxes = np.asarray(annotations[example_name]["boxes"], dtype=np.float32)
    predicted = np.asarray(proposals_by_image[example_name], dtype=np.float32)
    overlaps = iou_matrix(predicted, gt_boxes)
    best_indices = overlaps.argmax(axis=0)

    image_path = dataset_root / "images" / example_name
    with Image.open(image_path) as image:
        figure, axis = plt.subplots(figsize=(10, 7))
        axis.imshow(image.convert("RGB"))
        for gt_index, gt_box in enumerate(gt_boxes):
            xmin, ymin, xmax, ymax = gt_box
            axis.add_patch(
                patches.Rectangle(
                    (xmin, ymin),
                    xmax - xmin,
                    ymax - ymin,
                    linewidth=2,
                    edgecolor="lime",
                    facecolor="none",
                )
            )
            pred_box = predicted[best_indices[gt_index]]
            pxmin, pymin, pxmax, pymax = pred_box
            axis.add_patch(
                patches.Rectangle(
                    (pxmin, pymin),
                    pxmax - pxmin,
                    pymax - pymin,
                    linewidth=1.5,
                    edgecolor="red",
                    facecolor="none",
                    linestyle="--",
                )
            )
        axis.plot([], [], color="lime", label="Ground truth")
        axis.plot([], [], color="red", linestyle="--", label="Best proposal per GT")
        axis.legend(loc="upper right")
        axis.set_title(f"Best proposal matches: {example_name}")
        axis.axis("off")
        figure.tight_layout()
        figure.savefig(figures_dir / "proposal_example.png", dpi=200)
        plt.close(figure)


def evaluate(
    dataset_root: Path,
    proposal_path: Path,
    summary_path: Path,
    figures_dir: Path,
    splits_path: Path | None,
) -> dict[str, Any]:
    proposals_by_image = _load_proposals(proposal_path)
    splits = load_splits(dataset_root, splits_path)
    annotations = load_annotations(dataset_root)
    missing = [name for name in splits["train"] if name not in proposals_by_image]
    if missing:
        raise ValueError(
            f"Proposal file is missing {len(missing)} training images; "
            f"first missing: {missing[:5]}"
        )

    total_gt = sum(len(annotations[name]["boxes"]) for name in splits["train"])
    if total_gt == 0:
        raise ValueError("The training split contains no ground-truth boxes")
    recall_hits = {
        threshold: [0] * len(PROPOSAL_COUNTS) for threshold in IOU_THRESHOLDS
    }
    mabo_sums = [0.0] * len(PROPOSAL_COUNTS)
    for image_name in splits["train"]:
        gt_boxes = np.asarray(annotations[image_name]["boxes"], dtype=np.float32)
        if not len(gt_boxes):
            continue
        image_proposals = np.asarray(
            proposals_by_image[image_name], dtype=np.float32
        ).reshape(-1, 4)
        for index, count in enumerate(PROPOSAL_COUNTS):
            overlaps = iou_matrix(image_proposals[:count], gt_boxes)
            best_overlaps = (
                overlaps.max(axis=0)
                if len(overlaps)
                else np.zeros(len(gt_boxes), dtype=np.float32)
            )
            mabo_sums[index] += float(best_overlaps.sum())
            for threshold in IOU_THRESHOLDS:
                recall_hits[threshold][index] += int(
                    np.count_nonzero(best_overlaps >= threshold)
                )

    metrics: dict[str, Any] = {
        "proposal_counts": PROPOSAL_COUNTS,
        "recall": {
            str(threshold): [
                hits / total_gt for hits in recall_hits[threshold]
            ]
            for threshold in IOU_THRESHOLDS
        },
        "mabo": [value / total_gt for value in mabo_sums],
        "training_images": len(splits["train"]),
        "ground_truth_objects": total_gt,
        "proposal_file": str(proposal_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(metrics, indent=2) + "\n")
    _save_plots(
        metrics,
        dataset_root,
        splits,
        annotations,
        proposals_by_image,
        figures_dir,
    )
    print(f"Saved evaluation summary to {summary_path}")
    print(f"Recall @ IoU 0.5: {metrics['recall']['0.5']}")
    print(f"Recall @ IoU 0.7: {metrics['recall']['0.7']}")
    print(f"MABO: {metrics['mabo']}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--proposals",
        type=Path,
        default=PROJECT_ROOT / "results" / "proposals.pkl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "eval_summary.json",
    )
    parser.add_argument(
        "--figures_dir", type=Path, default=PROJECT_ROOT / "figures"
    )
    args = parser.parse_args()
    evaluate(
        args.dataset_root,
        args.proposals,
        args.summary,
        args.figures_dir,
        args.splits_path,
    )


if __name__ == "__main__":
    main()
