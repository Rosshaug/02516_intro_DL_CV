#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J pothole_part2
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 2:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

# Submit from project4/:  bsub -app c02516_1g.10gb < jobs/run_part2.sh  (needs results/labeled_proposals.pkl from Part 1)
set -euo pipefail

cd "${LS_SUBCWD:-$(pwd)}"
source ../.venv/bin/activate

python src/train_classifier.py --workers "${LSB_DJOB_NUMPROC:-4}"
