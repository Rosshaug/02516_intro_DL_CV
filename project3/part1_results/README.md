# Part 1 + loss ablation: material for the report

These are the numbers for Table 1 (models × datasets × splits) and Table 2 (loss/augmentation ablation).
They come from evaluating the saved checkpoints in `project3/weights/` under one protocol (branch `eval-protocol`,
DTU HPC). The U-Net checkpoints were not retrained; they were only re-evaluated (job 30060223). The encoder-decoder
was trained afterwards with `jobscripts/extra.sh` jobs 1–6 (job 30060405). All checkpoints were then evaluated
together (job 30060415), and the U-Net numbers came out identical to the first evaluation.

| File | What it is |
|---|---|
| `tables.tex` | Table 1 and Table 2 in LaTeX (booktabs, three decimals). They replace the report's current Tables 1 and 2. |
| `summary.csv` | One row per dataset × model × loss × augmentation × run set × split: mean, std and `n_seeds` per metric (4 decimals) |
| `per_run.csv` | Every individual run and split |
| `diagnostics.md` | DRIVE evaluation variants (resolution/FOV) and the threshold sweep |
| `eval/*.json` | Raw per-run output, including the pooled confusion counts |
| `unet_shapes.txt` | U-Net feature-map shapes at 256² and 512² (for the architecture sketch) |

Regenerate with `python evaluate_checkpoints.py --diagnose --sweep && python make_tables.py`, run on the HPC
via `jobscripts/eval.sh`. The scripts write to `project3/results/`, which is gitignored; this folder is a snapshot.

## 1. Evaluation protocol (applies to every number below)

- Sigmoid output thresholded at **p = 0.5**.
- **Native resolution:** logits are upsampled (bilinear) to the original image size before thresholding.
- **Confusion matrix pooled over the whole split**, not averaged per image. Dice, IoU, accuracy, sensitivity,
  specificity and precision are computed from it.
- **DRIVE: only pixels inside the FOV mask** count.
- Fixed splits from a seeded shuffle: PH2 140/30/30; DRIVE 12/4/4, all from the 20 labelled training images.
- **Checkpoint: the model after the last epoch.** Validation was only monitored, never used for model selection.

## 2. Runs: what each row is

**Every U-Net row is a single training run (n = 1).** No U-Net run used a fixed seed. Seeds were only added to
`train.py` later, for Part 2. The report currently says results are a mean over 3 seeds. **That is not true for
the U-Net rows or the ablation and must be removed.** Report one run per configuration instead. The exception is
the encoder-decoder, which has 3 seeds (next bullet).

- **Encoder-decoder (no skip connections):** 3 runs with seeds 0, 1, 2 (n = 3), reported as mean ± population std.
  Input 128×128, the only size the model accepts. BCE, Adam with lr 1e-3, no augmentation. PH2: 50 epochs at
  batch size 6. DRIVE: 300 epochs at batch size 4. Same hyper-parameters as the U-Net ablation runs, apart from
  the input size. The seed sets the initialisation and batch order; the data splits are fixed and do not depend
  on it. Like the U-Net, its 128² logits are upsampled to native size before scoring.
- **"BCE baseline"** is the first U-Net run per dataset, the "pilot" checkpoint. It was trained with an earlier
  version of `train.py` that did not record epochs, batch size or learning rate. **Table 1 uses this run**, as the
  original report did.
- **"BCE"** (and Focal / Weighted BCE) are the ablation runs: PH2 for 50 epochs at batch size 6, DRIVE for
  300 epochs at batch size 4. All use Adam with lr 1e-3; PH2 at 256², DRIVE at 512².
- **The two BCE runs per dataset are two separate trainings.** They cannot be shown to have identical
  settings. They are the only measure of run-to-run spread available. Test Dice differs by 0.010 on PH2
  (0.929 vs 0.919) and by 0.050 on DRIVE (0.653 vs 0.703).
- **DRIVE augmentation:** horizontal/vertical flips, rotation by any angle (±180°), and brightness, contrast
  and saturation jitter in [0.8, 1.2]. The augmented checkpoints were most likely trained while the code also
  applied **gamma jitter in [0.8, 1.2]**, which was removed from the code shortly afterwards.
- **Weighted BCE:** `pos_weight = (1 − f) / f`, where f is the mean foreground fraction of the training masks.

## 3. Table 1: BCE, no augmentation (U-Net: "BCE baseline" run, n = 1; encoder-decoder: n = 3, mean ± population std)

| Dataset | Model (input) | Split | Dice | IoU | Acc. | Sens. | Spec. | Prec. |
|---|---|---|---|---|---|---|---|---|
| PH2 | Encoder-decoder (128²), n = 3 | train | 0.953 ± 0.005 | 0.910 ± 0.009 | 0.968 ± 0.003 | 0.956 ± 0.012 | 0.974 ± 0.009 | 0.951 ± 0.015 |
| PH2 | Encoder-decoder (128²), n = 3 | val | 0.916 ± 0.005 | 0.846 ± 0.008 | 0.953 ± 0.004 | 0.930 ± 0.012 | 0.962 ± 0.010 | 0.904 ± 0.021 |
| PH2 | Encoder-decoder (128²), n = 3 | test | 0.920 ± 0.002 | 0.852 ± 0.003 | 0.955 ± 0.002 | 0.932 ± 0.023 | 0.964 ± 0.011 | 0.910 ± 0.024 |
| PH2 | U-Net (256²) | train | 0.936 | 0.879 | 0.957 | 0.925 | 0.973 | 0.947 |
| PH2 | U-Net (256²) | val | 0.922 | 0.856 | 0.958 | 0.909 | 0.976 | 0.936 |
| PH2 | U-Net (256²) | test | 0.929 | 0.868 | 0.961 | 0.931 | 0.972 | 0.928 |
| DRIVE | Encoder-decoder (128²), n = 3 | train | 0.231 ± 0.037 | 0.131 ± 0.024 | 0.884 ± 0.001 | 0.144 ± 0.029 | 0.987 ± 0.003 | 0.600 ± 0.001 |
| DRIVE | Encoder-decoder (128²), n = 3 | val | 0.111 ± 0.022 | 0.059 ± 0.013 | 0.855 ± 0.005 | 0.069 ± 0.018 | 0.976 ± 0.008 | 0.311 ± 0.018 |
| DRIVE | Encoder-decoder (128²), n = 3 | test | 0.106 ± 0.028 | 0.056 ± 0.016 | 0.851 ± 0.004 | 0.070 ± 0.022 | 0.966 ± 0.007 | 0.228 ± 0.031 |
| DRIVE | U-Net (512²) | train | 0.700 | 0.539 | 0.936 | 0.614 | 0.981 | 0.815 |
| DRIVE | U-Net (512²) | val | 0.652 | 0.484 | 0.923 | 0.542 | 0.982 | 0.819 |
| DRIVE | U-Net (512²) | test | 0.653 | 0.485 | 0.919 | 0.597 | 0.966 | 0.719 |

Encoder-decoder test Dice per seed (s0, s1, s2): PH2 0.917, 0.921, 0.922; DRIVE 0.101, 0.074, 0.143.

How to read it:
- **PH2:** without skip connections and at half the resolution, the encoder-decoder reaches 0.920 ± 0.002 test
  Dice, close to the U-Net (0.929). Lesions are large, smooth blobs, so fine spatial detail matters little.
- **DRIVE:** the encoder-decoder largely fails (test Dice 0.106 ± 0.028, sensitivity 0.070). At 128² most
  vessels are thinner than a pixel. Without skip connections the decoder has to rebuild them from an 8×8
  bottleneck. Its test accuracy (0.851) is even below predicting "no vessel" everywhere (0.872 inside the FOV),
  because the few vessel pixels it predicts are mostly wrong (precision 0.228). Training was not broken: the loss
  fell for all 300 epochs, and the models only started predicting vessels after about epoch 150. From then on,
  validation loss rose while training loss kept falling (over-fitting on 12 images). The U-Net's skip
  connections and 512² input are what make thin structures recoverable.

## 4. Table 2: loss / augmentation ablation, test split

| Dataset | Loss | Aug. | Dice | IoU | Acc. | Sens. | Spec. | Prec. |
|---|---|---|---|---|---|---|---|---|
| PH2 | BCE | no | 0.919 | 0.851 | 0.957 | 0.881 | 0.986 | 0.961 |
| PH2 | BCE baseline | no | 0.929 | 0.868 | 0.961 | 0.931 | 0.972 | 0.928 |
| PH2 | Focal | no | 0.921 | 0.854 | 0.955 | 0.953 | 0.956 | 0.891 |
| PH2 | Weighted BCE | no | 0.921 | 0.854 | 0.956 | 0.939 | 0.962 | 0.905 |
| DRIVE | BCE | no | 0.703 | 0.542 | 0.932 | 0.630 | 0.976 | 0.795 |
| DRIVE | BCE baseline | no | 0.653 | 0.485 | 0.919 | 0.597 | 0.966 | 0.719 |
| DRIVE | BCE | yes | 0.610 | 0.439 | 0.918 | 0.503 | 0.978 | 0.774 |
| DRIVE | Focal | yes | 0.645 | 0.477 | 0.924 | 0.541 | 0.980 | 0.800 |
| DRIVE | Weighted BCE | yes | 0.633 | 0.463 | 0.873 | 0.851 | 0.877 | 0.503 |

How to read it (n = 1 per row, so treat it as indicative, not as a ranking):
- **PH2:** the losses differ by 0.002 Dice, much less than the 0.010 between the two BCE runs. There is no
  evidence that any loss is better. Compared with the BCE ablation run, focal and weighted BCE have higher
  sensitivity and lower precision. The BCE baseline run lies in between, so even that may be run-to-run spread.
- **DRIVE:** the two BCE runs without augmentation span 0.653–0.703. All augmented runs score lower
  (0.610–0.645) on these four test images. Weighted BCE shifts strongly towards sensitivity (0.851) at the cost
  of precision (0.503), as the vessel class is upweighted.

## 5. Changes to the current report text

| Where | Old | New | Why |
|---|---|---|---|
| Table 1, DRIVE U-Net (test) | Dice 0.659, Acc 0.945, Sens 0.606, Spec 0.977 | 0.653, 0.919, 0.597, 0.966 (+ IoU 0.485, Prec 0.719) | Same checkpoint. The old numbers were computed at 512² over the whole image, including the black area outside the FOV. |
| Table 2, DRIVE "BCE_baseline" | 0.653 / 0.919 / 0.597 / 0.966 | unchanged; add IoU 0.485, Prec 0.719 | Already followed the protocol |
| Table 2, all rows | no IoU; no precision for DRIVE BCE + aug | IoU and precision for every row | |
| Text | "mean over 3 seeds" | one run per U-Net configuration; the encoder-decoder has 3 seeds | See section 2 |
| Text | baseline "repeated once with a different initialisation" | the two BCE rows are two separate runs; the second's settings were not recorded | See section 2 |

The values for the other rows are in `tables.tex`. Compare them with the current Overleaf tables row by row.

**The DRIVE accuracy gap in the old Tables 1 and 2** came only from the evaluation, not the model.
`diagnostics.md` shows the same checkpoint reproduces both old rows exactly: Table 1 at 512² over the whole
image, Table 2 at native size inside the FOV. Outside the FOV every pixel is easy background (about 31% of a
DRIVE image), which inflates accuracy and specificity. The smaller Dice/sensitivity difference comes from
scoring at 512² instead of native size.

## 6. Threshold

All tables use p = 0.5. The tuned PH2 threshold for weighted BCE reproduces: the validation-optimal threshold is
**0.65** (val Dice 0.913 at 0.5 → 0.918 at 0.65). Applied to the test set, Dice is 0.923 (vs 0.921 at 0.5). It
was chosen by hand on validation; no code in the repo selects it. If the report mentions it, say it was chosen
on the validation set, and keep the tables at 0.5. Other runs have validation optima between 0.20 and 0.75
(`diagnostics.md`), so 0.65 is specific to this run.

## 7. U-Net architecture (for the sketch)

See `unet_shapes.txt`.
- **Encoder:** 4 levels, each a 3×3 conv with 64 channels, then ReLU, then 2×2 max-pool.
- **Bottleneck:** one 3×3 conv at H/16.
- **Decoder:** 4 levels, each a nearest-neighbour ×2 upsample, then concatenation with the encoder feature map
  at the same resolution (128 channels), then a 3×3 conv to 64 channels.
- **Output:** the last conv gives 1 logit channel.
- **Size:** 372,033 parameters. No batch norm.

Spatial sizes: 256 → 128 → 64 → 32 → 16 (bottleneck) → 32 → 64 → 128 → 256; for 512² input, the same with
every size doubled (bottleneck 32²).

## 8. Notes

- **Std convention:** where a ± appears it is the population std (`ddof = 0`), the same as the Part 2 tables.
  With n = 1, tables show a single value.
- **Input images are resized with nearest-neighbour interpolation**, the same as the labels. That is how the
  models were trained, so evaluation does the same.
- **Part 2 tables may be on a different footing:** they were most likely made by `summarize.py` without
  `--native`, i.e. at 256² instead of native resolution. For PH2 that changes only the resolution (there is no
  FOV), so the effect should be small, but it differs from the protocol above.
