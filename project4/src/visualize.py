"""Print dataset statistics and save example images with ground-truth boxes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

from data_utils import (
    DEFAULT_DATASET_ROOT,
    PROJECT_ROOT,
    add_common_arguments,
    load_annotations,
    load_splits,
    print_dataset_statistics,
)


def save_examples(
    dataset_root: Path,
    image_names: list[str],
    annotations: dict,
    output_dir: Path,
    count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for image_name in image_names[:count]:
        image_path = dataset_root / "images" / image_name
        with Image.open(image_path) as image:
            figure, axis = plt.subplots(figsize=(10, 7))
            axis.imshow(image.convert("RGB"))
            for box, label in zip(
                annotations[image_name]["boxes"],
                annotations[image_name]["labels"],
            ):
                xmin, ymin, xmax, ymax = box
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
                axis.text(
                    xmin,
                    max(0, ymin - 4),
                    label,
                    color="black",
                    fontsize=8,
                    bbox={"facecolor": "lime", "alpha": 0.75, "pad": 1},
                )
            axis.axis("off")
            figure.tight_layout(pad=0)
            output_path = output_dir / f"gt_{Path(image_name).stem}.png"
            figure.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=0)
            plt.close(figure)
            print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument(
        "--output_dir", type=Path, default=PROJECT_ROOT / "figures"
    )
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be non-negative")

    splits = load_splits(args.dataset_root, args.splits_path)
    print_dataset_statistics(args.dataset_root, splits)
    annotations = load_annotations(args.dataset_root)
    save_examples(
        args.dataset_root,
        splits["train"],
        annotations,
        args.output_dir,
        args.samples,
    )


if __name__ == "__main__":
    main()
