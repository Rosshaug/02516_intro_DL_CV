# Project 4.1: Object proposals

The scripts use the PascalVOC XML files under
`/dtu/datasets1/02516/potholes/annotations/` and images under `images/`.
Proposal boxes use `[xmin, ymin, xmax, ymax]` in **original-image pixel
coordinates**; Selective Search may resize images internally, and extraction
scales boxes back before saving them.

Submit the job from `project4/` with `bsub < jobs/run_part1.sh`; the `../.venv`
environment must be available. The course queue's `c02516_1g.10gb` application
profile allows at most four task slots, so the script requests four CPU workers
(the application profile also reserves a GPU although this pipeline is
CPU-bound). The scripts can also be run individually with `--dataset_root` and
an optional `--splits_path`.

Image/XML pairs are collected in sorted filename order. If
`project4/splits.json` does not yet exist, the scripts use scikit-learn's
`train_test_split` with `test_size=0.1, random_state=42` to make train+val/test,
then split train+val with `test_size=0.2, random_state=42` into train/val. The
resulting filenames and split parameters are saved to `project4/splits.json`
and reused by all pipeline scripts. For the 665-image dataset this gives 478
train, 120 validation, and 67 test images.

Outputs:

- `figures/gt_*.png`: example ground-truth visualizations
- `results/proposals.pkl`: all-image Selective Search proposals and coordinate
  metadata
- `figures/recall_vs_k.png`, `figures/mabo_vs_k.png`, and
  `figures/proposal_example.png`: proposal evaluation figures
- `results/eval_summary.json`: recall at IoU 0.5/0.7 and MABO for each K
- `results/labeled_proposals.pkl`: train/val/test records containing labeled
  proposal boxes, labels, and original proposal indices. Labels are `1`
  (pothole), `0` (background), and ignored proposals are omitted from the
  records. Class counts and imbalance ratios are stored in the metadata.

## Part 1 Results & Handoff Notes for Part 2

### Recommended proposal count: K = 1000

On the 478-image training split (1,234 ground-truth potholes), the saved
`results/eval_summary.json` shows this recall/MABO trade-off:

| Proposals (K) | Recall@0.5 | Recall@0.7 | MABO |
| ---: | ---: | ---: | ---: |
| 500 | 82.3% | 48.8% | 0.661 |
| **1000** | **86.5%** | **56.2%** | **0.693** |
| 2000 | 87.0% | 58.2% | 0.701 |

K = 1000 is the recommended elbow: doubling K to 2000 costs twice as much
proposal processing for only +0.4 percentage points Recall@0.5 and +0.007
MABO.

### Labeled proposal format

`results/labeled_proposals.pkl` is a pickle containing `metadata` and
`splits` (`train`, `val`, `test`). Each split is a list of per-image records.
Each record has an `image` filename, `boxes` (`N x 4` NumPy array), `labels`
(`N`-element NumPy array), and `proposal_indices` mapping back to the original
Selective Search order. Boxes are `[xmin, ymin, xmax, ymax]` in
`original_image_pixels`.

The detector has two classes: `0 = background` (max IoU < 0.3) and
`1 = pothole` (max IoU >= 0.5). Ambiguous proposals (`0.3 <= max IoU < 0.5`)
are omitted from each record. To use the recommended first 1000 proposals per
image, filter by the preserved proposal indices:

```python
import pickle

with open("results/labeled_proposals.pkl", "rb") as f:
    proposal_data = pickle.load(f)

record = next(
    item for item in proposal_data["splits"]["train"]
    if item["image"] == "potholes106.png"
)
keep = record["proposal_indices"] < 1000
boxes = record["boxes"][keep]
labels = record["labels"][keep]
```

### Class imbalance and Part 2 dataloader guidance

Counts below are from the labeled proposals; ignored proposals are excluded
from the positive/background counts.

| Split | Positive | Background | Background:positive | Positive fraction | Ignored |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 11,398 | 344,866 | 30.3:1 | 3.2% | 14,723 |
| Val | 2,904 | 80,810 | 27.8:1 | 3.5% | 3,921 |
| Test | 1,604 | 50,351 | 31.4:1 | 3.1% | 2,010 |

A naive classifier predicting background for every labeled validation proposal
would achieve about 96.5% accuracy. Part 2 should address the roughly 30:1
imbalance in sampling or loss (for example, R-CNN-style balanced mini-batches
with 25% positive / 75% background, `WeightedRandomSampler`, or a
class-weighted loss). Report per-class accuracy, precision, recall, and F1
alongside overall validation classification accuracy.

Reuse `project4/splits.json` unchanged across Parts 1, 2, and 3 (478 train,
120 val, 67 test). Keep the test split untouched during training and
validation.
