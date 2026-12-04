"""Proposal crop dataset and CNN shared by training (Part 2) and detection (Part 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

CROP_SIZE = 224
NUM_CLASSES = 2  # N + 1: 0 = background, 1 = pothole

# Resize the proposal crop and normalize with the ImageNet statistics that the
# pretrained backbone expects. No augmentation.
CROP_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((CROP_SIZE, CROP_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_images(dataset_root: Path, image_names: list[str]) -> dict[str, Image.Image]:
    """Load the images into memory once so crops do not re-read files."""
    images = {}
    for name in image_names:
        with Image.open(dataset_root / "images" / name) as image:
            images[name] = image.convert("RGB")
    return images


def proposal_items(
    records: list[dict[str, Any]], max_proposals: int
) -> list[tuple[str, np.ndarray, int]]:
    """Flatten labeled per-image records into (image, box, label) items,
    keeping only the first ``max_proposals`` Selective Search proposals."""
    items = []
    for record in records:
        keep = record["proposal_indices"] < max_proposals
        for box, label in zip(record["boxes"][keep], record["labels"][keep]):
            items.append((record["image"], box, int(label)))
    return items


class ProposalCrops(Dataset):
    """Crops each proposal box from its image and resizes it to CROP_SIZE."""

    def __init__(
        self, images: dict[str, Image.Image], items: list[tuple[str, np.ndarray, int]]
    ) -> None:
        self.images = images
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_name, box, label = self.items[index]
        crop = self.images[image_name].crop(tuple(int(v) for v in box))
        return CROP_TRANSFORM(crop), label


def build_model(pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained ResNet-18 with a new (N+1)-class output layer."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model
