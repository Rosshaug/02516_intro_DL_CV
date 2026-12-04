#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J pothole_part3
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 0:30
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

# Submit from project4/:  bsub -app c02516_1g.10gb < jobs/run_part3.sh  (needs results/classifier.pt from Part 2)
set -euo pipefail

cd "${LS_SUBCWD:-$(pwd)}"
source ../.venv/bin/activate

python src/detect.py --workers "${LSB_DJOB_NUMPROC:-4}"
