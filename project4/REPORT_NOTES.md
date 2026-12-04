# Project 4 report notes

Everything needed to write the Project 4 report (all three parts, at most 3
pages). All numbers come from the committed files in `results/`, and all figures
are in `figures/`. Nothing needs to be re-run.

**Deadline: Sunday 6 December, 20:00.**

---

## Part 4.1: Object proposals

### Data (task 4.1.1)
- 665 images with PascalVOC XML boxes and one class (pothole). The dataset folder
  has no split file, so we made a fixed random split (seed 42):
  **478 train / 120 val / 67 test** images (`splits.json`).
- Training split: 1,234 potholes (mean 2.6 per image, max 18). Most images are
  about 400×300 to 400×400 px. Pothole sizes vary a lot (median box area about
  3,500 px², 90th percentile about 27,000 px²).
- Figures: `figures/gt_potholes*.png` (ground-truth examples; pick 1–2).

### Proposal extraction (task 4.1.2)
- OpenCV **Selective Search, fast mode**. Each image is resized so its longest
  side is 512 px before running Selective Search (the lecture suggests about 500),
  and the boxes are scaled back to original coordinates. About 1.1 s per image.
- Figure: `figures/proposal_example.png`.

### Proposal evaluation (task 4.1.3)
Training split, 1,234 ground-truth boxes (`results/eval_summary.json`).
Recall is the share of ground-truth boxes with at least one proposal above the
IoU threshold. MABO is the mean, over boxes, of the best IoU any proposal
reaches.

| Proposals per image (K) | Recall@0.5 | Recall@0.7 | MABO |
| ---: | ---: | ---: | ---: |
| 100 | 50.6 % | 22.2 % | 0.480 |
| 500 | 82.7 % | 47.8 % | 0.662 |
| **1000** | **86.8 %** | **55.7 %** | **0.694** |
| 2000 | 87.0 % | 58.2 % | 0.701 |

- **We chose K = 1000**, where the curves level off: going from 1000 to 2000
  proposals doubles the cost for +0.2 points of recall.
- About 13 % of potholes are never covered at IoU 0.5. That limits the whole
  detector (see Part 3).
- Recall@0.7 is much lower than Recall@0.5, so the proposals are often loose
  around the potholes.
- Figures: `figures/recall_vs_k.png`, `figures/mabo_vs_k.png`.

### Labelling proposals (task 4.1.4)
Labels come from a proposal's highest IoU with any ground-truth box:
- **≥ 0.5 → pothole**
- **< 0.3 → background**
- **0.3–0.5 → not used** (ambiguous)

These are the lecture's k1 = 0.3, k2 = 0.5 (slide 86).

Counts over all proposals:

| Split | Pothole | Background | Background : pothole | Not used |
| --- | ---: | ---: | ---: | ---: |
| Train | 11,398 | 344,866 | 30 : 1 | 14,723 |
| Val | 2,904 | 80,810 | 28 : 1 | 3,921 |
| Test | 1,604 | 50,351 | 31 : 1 | 2,010 |

With the first 1000 proposals per image (what training and validation use):
train has 9,268 pothole / 296,384 background; val has 2,391 / 71,295.

---

## Part 4.2: Proposal classifier

### Model (task 4.2.1)
- **ImageNet-pretrained ResNet-18**. Its 1000-class output layer is replaced by a
  new layer with **N+1 = 2 outputs** (background, pothole). This is the
  lecture's fine-tuning recipe (slides 75, 87).

### Dataloader and class imbalance (task 4.2.2)
- Each proposal is cropped **exactly at its box** and **resized ("warped") to
  224×224**, then normalised with ImageNet statistics. **No data augmentation.**
- Imbalance: about 30 background proposals for every pothole. Each epoch uses **all
  pothole proposals + a fresh random sample of 3× as many background
  proposals** (25 % pothole / 75 % background, as recommended in the lecture,
  slide 88). That gives 9,268 + 27,804 = 37,072 crops per epoch. New background
  crops are drawn every epoch, so over 10 epochs the model sees about 186k
  distinct background proposals (about 63 % of all of them).

### Fine-tuning (task 4.2.3)
- Adam, learning rate 1e-4, batch size 64, cross-entropy loss, **10 epochs**; the
  final model is used. About 53 s per epoch on an A100.
- Figure: `figures/classifier_training.png` (loss curves and validation metrics).

### Validation classification results (task 4.2.4)
All 73,686 labelled validation proposals (first 1000 per image, natural
imbalance), from `results/classifier_metrics.json`:

| Class | Precision | Recall | F1 | Count |
| --- | ---: | ---: | ---: | ---: |
| Background | 0.989 | 0.991 | 0.990 | 71,295 |
| Pothole | 0.720 | 0.662 | 0.690 | 2,391 |
| **Overall accuracy** | | | **98.1 %** | 73,686 |

Confusion matrix (rows = true class, columns = predicted):

|  | Predicted background | Predicted pothole |
| --- | ---: | ---: |
| True background | 70,679 | 616 |
| True pothole | 807 | 1,584 |

Per epoch (validation): pothole F1 goes 0.61 → 0.65 → 0.60 → 0.65 → 0.68 →
0.66 → 0.67 → 0.69 → 0.71 → 0.69. Validation loss levels off from about epoch 4
(0.078 → 0.071) while training loss keeps falling (0.156 → 0.016).

**Discussion points**
- **Accuracy alone is misleading.** Predicting "background" for every proposal
  already gives **96.8 %** accuracy (71,295 / 73,686). That's why we report
  per-class precision, recall and F1. Pothole F1 (0.69) is the meaningful number.
- Training loss is lower than validation loss partly because training uses
  balanced 1:3 batches, while validation has the natural ~1:30 imbalance and many
  hard background boxes. Some overfitting is also visible: training accuracy is
  99.4 %, and validation F1 levels off after about epoch 8.
- As the task notes, this is **classification accuracy per proposal, not
  detection performance**. A pothole is covered by many overlapping proposals,
  and detection only needs one good one.

---

## Part 4.3: Testing the detector

### Applying the CNN (task 4.3.1)
- The first 1000 proposals of each of the 67 test images (45,137 boxes in total)
  are scored. **Score = softmax probability for "pothole".** No score cut-off
  is applied, because AP needs the full ranking.

### NMS (task 4.3.2)
- Our own greedy NMS: sort boxes by score, keep the highest, discard
  the remaining boxes with **IoU > 0.3** to it, repeat (the R-CNN value).
  We checked that it gives exactly the same result as `torchvision.ops.nms`.
- 45,137 detections → **12,729 after NMS**.

### Average Precision (task 4.3.3)
- Pascal VOC style:
  - Sort all test detections by score.
  - A detection is a **true positive** if its IoU with a not-yet-matched
    ground-truth box is **≥ 0.5**. Otherwise it is a false positive, and a
    duplicate match is also a false positive (as in lecture slide 93).
  - AP = area under the precision–recall curve (all-point interpolation).

Results on 179 test potholes (`results/detection_results.json`):

| | Value |
| --- | ---: |
| **AP@0.5 with NMS** | **0.379** |
| AP@0.5 without NMS | 0.101 |
| Highest recall the detector reaches | 74.3 % |
| Highest recall the proposals allow (test, IoU ≥ 0.5) | 86.6 % |

- Figures: `figures/precision_recall.png` (precision–recall curves with and
  without NMS, plus the recall limit from the proposals),
  `figures/test_detections.png` (6 test images: detections with score ≥ 0.5 in
  green, ground truth in white).

**Discussion points**
- **NMS is essential (AP 0.10 → 0.38).** Without it each pothole gets many
  overlapping high-scoring boxes, and all but one count as false positives.
- **The proposals limit recall:** 13.4 % of test potholes have no proposal with
  IoU ≥ 0.5, so even a perfect classifier cannot detect them (dashed line in the
  plot). The classifier finds 74.3 % out of the possible 86.6 %.
- Precision is high (about 0.8–0.9) up to about 20 % recall, then drops as
  lower-confidence boxes are included.
- **Failure modes visible in `test_detections.png`:**
  - **Partial boxes** covering only part of a pothole get high scores
    (potholes356, potholes422). One reason: proposals with IoU 0.3–0.5 were
    left out of training, so the classifier never learned to reject "part of a
    pothole".
  - **Nested boxes survive NMS:** a small box inside a large one has a low IoU
    with it (potholes302, potholes351).
  - **Missed potholes** are mostly small, blurry or cut off at the image edge
    (potholes524, potholes491).
- These explain why classification F1 (0.69) is much higher than detection AP
  (0.38): detection also requires accurate box positions and one box per
  pothole.
- **Natural improvements (not implemented, to keep the pipeline simple):**
  - bounding-box regression to tighten loose proposals (R-CNN step 5; the
    lecture's slide 91 shows it improving mAP)
  - more or better proposals (Selective Search quality mode, Edge Boxes)
  - horizontal-flip augmentation

---

## Suggested report layout (3 pages)
1. **Introduction + data** (short): task, dataset, split, one ground-truth figure.
2. **Proposals (4.1):** Selective Search setup, recall/MABO figure and table,
   choice of K = 1000, labelling thresholds, imbalance table.
3. **Classifier (4.2):** model, crop/resize, 25/75 sampling, training setup,
   training-curve figure, validation table, the 96.8 % baseline point.
4. **Detection (4.3):** NMS, AP definition, PR figure, AP table, detection
   examples, failure modes, improvements.
