"""Part 3: apply the trained proposal classifier to the test images, remove
overlapping boxes with non-maximum suppression (NMS), and evaluate the
detections with Average Precision (AP)."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from classifier import ProposalCrops, build_model, load_images
from data_utils import DEFAULT_DATASET_ROOT, PROJECT_ROOT, load_annotations, load_splits
from evaluate_proposals import iou_matrix


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS: repeatedly keep the highest-scoring box and discard the
    remaining boxes that overlap it with IoU above ``iou_threshold``.
    Returns indices of the kept boxes, highest score first."""
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        best = order[0]
        keep.append(best)
        rest = order[1:]
        overlaps = iou_matrix(boxes[rest], boxes[best : best + 1])[:, 0]
        order = rest[overlaps <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def average_precision(detections, ground_truth, iou_threshold: float = 0.5):
    """Pascal VOC-style AP for one class.

    detections: list of (image, score, box); ground_truth: image -> array of boxes.
    Detections are processed in descending score order. A detection is a true
    positive if its best-overlapping, not yet matched ground-truth box has
    IoU >= ``iou_threshold``; otherwise (including duplicates) it is a false
    positive. AP is the area under the precision-recall curve after making
    precision monotonically decreasing (all-point interpolation)."""
    num_gt = sum(len(boxes) for boxes in ground_truth.values())
    matched = {image: np.zeros(len(boxes), dtype=bool) for image, boxes in ground_truth.items()}
    detections = sorted(detections, key=lambda d: -d[1])
    true_positive = np.zeros(len(detections))
    for i, (image, _, box) in enumerate(detections):
        gt_boxes = ground_truth[image]
        if len(gt_boxes) == 0:
            continue
        overlaps = iou_matrix(box[None].astype(np.float32), gt_boxes)[0]
        best = int(np.argmax(overlaps))
        if overlaps[best] >= iou_threshold and not matched[image][best]:
            matched[image][best] = True
            true_positive[i] = 1
    cum_tp = np.cumsum(true_positive)
    recall = cum_tp / num_gt
    precision = cum_tp / np.arange(1, len(detections) + 1)

    # All-point interpolated area under the PR curve.
    r = np.concatenate([[0.0], recall, [recall[-1] if len(recall) else 0.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    for k in range(len(p) - 2, -1, -1):
        p[k] = max(p[k], p[k + 1])
    changes = np.flatnonzero(r[1:] != r[:-1])
    ap = float(np.sum((r[changes + 1] - r[changes]) * p[changes + 1]))
    return ap, precision, recall


@torch.no_grad()
def score_proposals(model, images, boxes_by_image, device, workers):
    """Return the softmax pothole probability for every proposal."""
    items = [
        (name, box, 0) for name, boxes in boxes_by_image.items() for box in boxes
    ]
    loader = DataLoader(
        ProposalCrops(images, items), batch_size=256, num_workers=workers, pin_memory=True
    )
    scores = []
    for crops, _ in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(crops.to(device, non_blocking=True))
        scores.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    scores = torch.cat(scores).numpy()
    by_image, start = {}, 0
    for name, boxes in boxes_by_image.items():
        by_image[name] = scores[start : start + len(boxes)]
        start += len(boxes)
    return by_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--proposals", type=Path, default=PROJECT_ROOT / "results" / "proposals.pkl")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "results" / "classifier.pt")
    parser.add_argument("--max_proposals", type=int, default=1000)
    parser.add_argument("--nms_iou", type=float, default=0.3)
    parser.add_argument("--ap_iou", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 4)))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    test_names = load_splits(args.dataset_root)["test"]
    annotations = load_annotations(args.dataset_root)
    ground_truth = {
        name: np.asarray(annotations[name]["boxes"], dtype=np.float32).reshape(-1, 4)
        for name in test_names
    }
    with args.proposals.open("rb") as file:
        all_proposals = pickle.load(file)["proposals"]
    proposals = {
        name: np.asarray(all_proposals[name], dtype=np.int32).reshape(-1, 4)[: args.max_proposals]
        for name in test_names
    }
    print(f"Test: {len(test_names)} images, "
          f"{sum(len(b) for b in ground_truth.values())} potholes, "
          f"{sum(len(b) for b in proposals.values())} proposals")

    # 1. Apply the CNN to all proposals of the test images.
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model.to(device).eval()
    images = load_images(args.dataset_root, test_names)
    scores = score_proposals(model, images, proposals, device, args.workers)

    # 2. NMS per image.
    before_nms, after_nms = [], []
    kept = {}
    for name in test_names:
        boxes, image_scores = proposals[name], scores[name]
        before_nms += [(name, s, b) for s, b in zip(image_scores, boxes)]
        keep = nms(boxes.astype(np.float32), image_scores, args.nms_iou)
        kept[name] = (boxes[keep], image_scores[keep])
        after_nms += [(name, image_scores[i], boxes[i]) for i in keep]
    print(f"Detections: {len(before_nms)} before NMS, {len(after_nms)} after NMS")

    # 3. AP.
    ap, precision, recall = average_precision(after_nms, ground_truth, args.ap_iou)
    ap_no_nms, precision_no_nms, recall_no_nms = average_precision(
        before_nms, ground_truth, args.ap_iou
    )
    # Upper bound on recall: potholes covered by at least one proposal.
    covered = sum(
        int((iou_matrix(proposals[n].astype(np.float32), ground_truth[n]).max(axis=0)
             >= args.ap_iou).sum())
        for n in test_names
    )
    num_gt = sum(len(b) for b in ground_truth.values())
    results = {
        "ap_iou": args.ap_iou,
        "nms_iou": args.nms_iou,
        "max_proposals": args.max_proposals,
        "AP": ap,
        "AP_without_nms": ap_no_nms,
        "max_recall": float(recall[-1]),
        "proposal_recall_upper_bound": covered / num_gt,
        "num_ground_truth": num_gt,
        "detections_before_nms": len(before_nms),
        "detections_after_nms": len(after_nms),
    }
    print(json.dumps(results, indent=2))

    results_dir, figures_dir = PROJECT_ROOT / "results", PROJECT_ROOT / "figures"
    with (results_dir / "detection_results.json").open("w") as file:
        json.dump(results, file, indent=2)
    with (results_dir / "test_detections.pkl").open("wb") as file:
        pickle.dump({"after_nms": kept, "scores_before_nms": scores, "proposals": proposals}, file)

    fig, axis = plt.subplots(figsize=(5, 4.5))
    axis.plot(recall, precision, label=f"with NMS (AP = {ap:.3f})")
    axis.plot(recall_no_nms, precision_no_nms, label=f"without NMS (AP = {ap_no_nms:.3f})", alpha=0.7)
    axis.axvline(covered / num_gt, color="gray", linestyle="--", label="proposal recall upper bound")
    axis.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02),
             title=f"Test precision-recall (IoU {args.ap_iou})")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "precision_recall.png", dpi=150)

    # Example detections (score >= 0.5 after NMS) for the first test images.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, name in zip(axes.flat, test_names):
        axis.imshow(images[name])
        for box in ground_truth[name]:
            axis.add_patch(plt.Rectangle(box[:2], *(box[2:] - box[:2]), fill=False, ec="white", lw=2))
        for box, score in zip(*kept[name]):
            if score >= 0.5:
                axis.add_patch(plt.Rectangle(box[:2], *(box[2:] - box[:2]), fill=False, ec="lime", lw=2))
                axis.text(box[0], box[1] - 3, f"{score:.2f}", color="lime", fontsize=8)
        axis.set_title(name)
        axis.axis("off")
    fig.suptitle("Test detections after NMS, score >= 0.5 (green) and ground truth (white)")
    fig.tight_layout()
    fig.savefig(figures_dir / "test_detections.png", dpi=120)


if __name__ == "__main__":
    main()
