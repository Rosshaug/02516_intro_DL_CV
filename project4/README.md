# Project 4: Detecting potholes (R-CNN-style object detector)

A simple R-CNN-style detector following the lecture's "basic object detector":
Selective Search proposals → crop and resize each proposal → fine-tuned
ImageNet CNN with N+1 = 2 outputs (background, pothole) → NMS → Average
Precision.

**Writing the report?** See [REPORT_NOTES.md](REPORT_NOTES.md). It has every
number, figure and discussion point, so nothing needs to be re-run.

## Layout

| Path | What |
| --- | --- |
| `src/data_utils.py` | PascalVOC parsing, deterministic train/val/test split |
| `src/visualize.py` | Ground-truth example figures (4.1.1) |
| `src/extract_proposals.py` | Selective Search proposals for all images (4.1.2) |
| `src/evaluate_proposals.py` | Recall / MABO against number of proposals (4.1.3) |
| `src/prepare_proposals.py` | Label proposals as pothole / background (4.1.4) |
| `src/classifier.py` | Proposal crop dataset and ResNet-18 model (4.2.1–4.2.2) |
| `src/train_classifier.py` | Balanced fine-tuning and validation metrics (4.2.2–4.2.4) |
| `src/detect.py` | Test-set scoring, NMS from scratch, AP (4.3.1–4.3.3) |
| `jobs/run_part{1,2,3}.sh` | LSF job scripts, one per part |
| `splits.json` | Fixed split: 478 train / 120 val / 67 test images |
| `figures/` | All report figures (committed) |
| `results/*.json`, `results/test_detections.pkl` | Committed results (see below) |

## Running

Run from `project4/` with the repo's uv environment (`../.venv`). The parts
depend on each other in order:

```bash
bsub -app c02516_1g.10gb < jobs/run_part1.sh   # ~6 min, CPU only (Selective Search)
bsub -app c02516_1g.10gb < jobs/run_part2.sh   # ~10 min on an A100
bsub -app c02516_1g.10gb < jobs/run_part3.sh   # ~1 min
```

If the course queue is closed, `bsub -q gpua100 < jobs/run_part2.sh` (or
`gpul40s`) works too. **Do not use `gpuv100`**: the installed PyTorch (CUDA 13)
does not support V100 GPUs. Selective Search needs `opencv-contrib-python-headless`,
which is in `pyproject.toml`.

## Committed vs. regenerated results

`results/` is git-ignored except for the small files the report needs, which
were added with `git add -f`:

- `results/eval_summary.json`: Part 1 proposal recall/MABO for each K
- `results/classifier_metrics.json`: Part 2 per-epoch history and final validation metrics
- `results/detection_results.json`: Part 3 AP and related numbers
- `results/test_detections.pkl`: Part 3 scores for every test proposal and the boxes kept after NMS (enough to recompute AP or redraw detection figures without a GPU)

Not committed (large; regenerate with the job scripts): `proposals.pkl`
(Part 1), `labeled_proposals.pkl` (Part 1), and `classifier.pt` (the trained
model, 45 MB; Part 2).

## Method summary

- **Proposals:** OpenCV Selective Search, fast mode, image longest side resized
  to 512 px, boxes mapped back to original pixels. The first **K = 1000**
  proposals per image are used.
- **Labels:** max IoU with a ground-truth box ≥ 0.5 → pothole; < 0.3 →
  background; in between → not used.
- **Classifier:** ImageNet-pretrained ResNet-18 with its last layer replaced
  by a 2-class layer. Input is the proposal box cropped exactly and resized to
  224×224 with ImageNet normalisation. No augmentation.
- **Class imbalance:** each epoch uses all pothole proposals plus a fresh
  random sample of 3× as many background proposals (25 % / 75 %, as in the
  lecture).
- **Training:** Adam, lr 1e-4, batch 64, cross-entropy, 10 epochs; the final
  model is used.
- **Detection:** score = softmax pothole probability for all 1000 proposals
  per test image, no score threshold; greedy NMS at IoU 0.3; Pascal VOC
  all-point AP at IoU 0.5.

## Data format notes

Boxes are `[xmin, ymin, xmax, ymax]` in original-image pixel coordinates.
`results/labeled_proposals.pkl` holds `metadata` and `splits`
(`train`/`val`/`test`), each a list of per-image records with `image`,
`boxes`, `labels` (1 pothole, 0 background) and `proposal_indices` (position
in the Selective Search order; `< 1000` selects the first 1000 proposals).
