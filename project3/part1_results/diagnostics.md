# Diagnostics (from re-evaluated checkpoints)

## DRIVE U-Net BCE: which evaluation reproduces which report number

Report Table 1: {'dice': 0.659, 'accuracy': 0.945, 'sensitivity': 0.606, 'specificity': 0.977}
Report Table 2 "BCE_baseline": {'dice': 0.653, 'accuracy': 0.919, 'sensitivity': 0.597, 'specificity': 0.966}

| run | split | mode | Dice | Acc. | Sens. | Spec. | matches |
|---|---|---|---|---|---|---|---|
| UNet_drive_512_922f670b | val | native_fov | 0.652 | 0.923 | 0.542 | 0.982 |  |
| UNet_drive_512_922f670b | val | native_whole | 0.652 | 0.947 | 0.542 | 0.988 |  |
| UNet_drive_512_922f670b | val | model_whole | 0.660 | 0.948 | 0.552 | 0.988 |  |
| UNet_drive_512_922f670b | val | model_fov | 0.660 | 0.924 | 0.552 | 0.982 |  |
| UNet_drive_512_922f670b | test | native_fov | 0.653 | 0.919 | 0.597 | 0.966 | Table 2 |
| UNet_drive_512_922f670b | test | native_whole | 0.653 | 0.944 | 0.597 | 0.977 |  |
| UNet_drive_512_922f670b | test | model_whole | 0.659 | 0.945 | 0.606 | 0.977 | Table 1 |
| UNet_drive_512_922f670b | test | model_fov | 0.659 | 0.920 | 0.606 | 0.966 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | val | native_fov | 0.726 | 0.935 | 0.640 | 0.981 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | val | native_whole | 0.726 | 0.955 | 0.640 | 0.988 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | val | model_whole | 0.731 | 0.956 | 0.649 | 0.987 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | val | model_fov | 0.731 | 0.936 | 0.649 | 0.981 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | test | native_fov | 0.703 | 0.932 | 0.630 | 0.976 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | test | native_whole | 0.703 | 0.953 | 0.629 | 0.984 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | test | model_whole | 0.707 | 0.953 | 0.639 | 0.984 |  |
| UNet_drive_512_bce_e300_bs4_lr0.001 | test | model_fov | 0.707 | 0.932 | 0.639 | 0.975 |  |

## Threshold sweep (native resolution, FOV for DRIVE). Not used in the tables (they use p = 0.5)

| run | val-optimal p | val Dice @0.5 | val Dice @opt | test Dice @0.5 | test Dice @val-opt |
|---|---|---|---|---|---|
| EncDec_drive_128_bce_e300_bs4_lr0.001_s0 | 0.10 | 0.104 | 0.257 | 0.101 | 0.250 |
| EncDec_drive_128_bce_e300_bs4_lr0.001_s1 | 0.15 | 0.087 | 0.253 | 0.074 | 0.248 |
| EncDec_drive_128_bce_e300_bs4_lr0.001_s2 | 0.05 | 0.141 | 0.253 | 0.143 | 0.242 |
| EncDec_ph2_128_bce_e50_bs6_lr0.001_s0 | 0.65 | 0.914 | 0.917 | 0.917 | 0.919 |
| EncDec_ph2_128_bce_e50_bs6_lr0.001_s1 | 0.60 | 0.912 | 0.914 | 0.921 | 0.924 |
| EncDec_ph2_128_bce_e50_bs6_lr0.001_s2 | 0.40 | 0.923 | 0.924 | 0.921 | 0.924 |
| UNet_drive_512_922f670b | 0.25 | 0.652 | 0.697 | 0.653 | 0.662 |
| UNet_drive_512_bce_aug_e300_bs4_lr0.001 | 0.20 | 0.611 | 0.686 | 0.610 | 0.659 |
| UNet_drive_512_bce_e300_bs4_lr0.001 | 0.30 | 0.726 | 0.747 | 0.703 | 0.709 |
| UNet_drive_512_focal_aug_e300_bs4_lr0.001 | 0.40 | 0.679 | 0.734 | 0.645 | 0.682 |
| UNet_drive_512_wbce_aug_e300_bs4_lr0.001 | 0.75 | 0.685 | 0.725 | 0.633 | 0.691 |
| UNet_ph2_256_066a4084 | 0.45 | 0.922 | 0.923 | 0.929 | 0.928 |
| UNet_ph2_256_bce_e50_bs6_lr0.001 | 0.30 | 0.914 | 0.921 | 0.919 | 0.928 |
| UNet_ph2_256_focal_e50_bs6_lr0.001 | 0.55 | 0.914 | 0.922 | 0.921 | 0.925 |
| UNet_ph2_256_wbce_e50_bs6_lr0.001 | 0.65 | 0.913 | 0.918 | 0.921 | 0.923 |
