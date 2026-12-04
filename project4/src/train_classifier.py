"""Part 2: fine-tune a CNN to classify proposals as background or pothole,
then report classification metrics on the validation split."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader

from classifier import ProposalCrops, build_model, load_images, proposal_items
from data_utils import DEFAULT_DATASET_ROOT, PROJECT_ROOT


def sample_epoch(items, background_ratio: int, rng: np.random.Generator):
    """All positive proposals plus a fresh random draw of
    ``background_ratio`` times as many background proposals."""
    positives = [item for item in items if item[2] == 1]
    backgrounds = [item for item in items if item[2] == 0]
    count = min(len(backgrounds), background_ratio * len(positives))
    chosen = rng.choice(len(backgrounds), size=count, replace=False)
    return positives + [backgrounds[i] for i in chosen]


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    losses, predictions, targets = [], [], []
    for crops, labels in loader:
        crops, labels = crops.to(device, non_blocking=True), labels.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(crops)
        losses.append(criterion(logits.float(), labels).item() * len(labels))
        predictions.append(logits.argmax(1).cpu())
        targets.append(labels.cpu())
    predictions = torch.cat(predictions).numpy()
    targets = torch.cat(targets).numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=[0, 1], zero_division=0
    )
    return {
        "loss": sum(losses) / len(targets),
        "accuracy": accuracy_score(targets, predictions),
        "per_class": {
            name: {
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
            for c, name in enumerate(["background", "pothole"])
        },
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--labeled_proposals",
        type=Path,
        default=PROJECT_ROOT / "results" / "labeled_proposals.pkl",
    )
    parser.add_argument("--max_proposals", type=int, default=1000)
    parser.add_argument("--background_ratio", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("LSB_DJOB_NUMPROC", 4))
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    with args.labeled_proposals.open("rb") as file:
        splits = pickle.load(file)["splits"]
    train_items = proposal_items(splits["train"], args.max_proposals)
    val_items = proposal_items(splits["val"], args.max_proposals)
    for name, items in [("train", train_items), ("val", val_items)]:
        pos = sum(label for _, _, label in items)
        print(f"{name}: {pos} pothole / {len(items) - pos} background proposals")

    image_names = [r["image"] for r in splits["train"] + splits["val"]]
    images = load_images(args.dataset_root, image_names)

    val_loader = DataLoader(
        ProposalCrops(images, val_items),
        batch_size=256,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        epoch_items = sample_epoch(train_items, args.background_ratio, rng)
        train_loader = DataLoader(
            ProposalCrops(images, epoch_items),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
        )
        model.train()
        total_loss, total_correct, total = 0.0, 0, 0
        for crops, labels in train_loader:
            crops, labels = crops.to(device, non_blocking=True), labels.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(crops)
            loss = criterion(logits.float(), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            total_correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        val = evaluate(model, val_loader, device, criterion)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / total,
            "train_accuracy": total_correct / total,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_pothole_precision": val["per_class"]["pothole"]["precision"],
            "val_pothole_recall": val["per_class"]["pothole"]["recall"],
            "val_pothole_f1": val["per_class"]["pothole"]["f1"],
        }
        history.append(row)
        print(
            f"epoch {epoch:2d} | train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.3f}"
            f" | val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.3f}"
            f" pothole P {row['val_pothole_precision']:.3f} R {row['val_pothole_recall']:.3f}"
            f" F1 {row['val_pothole_f1']:.3f} | {time.time() - start:.0f}s",
            flush=True,
        )

    results_dir = PROJECT_ROOT / "results"
    figures_dir = PROJECT_ROOT / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), results_dir / "classifier.pt")
    with (results_dir / "classifier_metrics.json").open("w") as file:
        json.dump({"args": {k: str(v) for k, v in vars(args).items()},
                   "history": history, "final_val": val}, file, indent=2)

    epochs = [row["epoch"] for row in history]
    fig, (ax_loss, ax_metric) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train (balanced 1:3)")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], label="val (all proposals)")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax_loss.legend()
    for key, label in [
        ("val_accuracy", "accuracy"),
        ("val_pothole_precision", "pothole precision"),
        ("val_pothole_recall", "pothole recall"),
        ("val_pothole_f1", "pothole F1"),
    ]:
        ax_metric.plot(epochs, [r[key] for r in history], label=label)
    ax_metric.set(xlabel="epoch", title="Validation classification", ylim=(0, 1))
    ax_metric.legend()
    for axis in (ax_loss, ax_metric):
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "classifier_training.png", dpi=150)

    print("Final validation metrics:")
    print(json.dumps(val, indent=2))


if __name__ == "__main__":
    main()
