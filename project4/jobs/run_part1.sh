#!/bin/bash
# Submit from project4/:  mkdir -p logs && bsub -app c02516_1g.10gb < jobs/run_part1.sh
#BSUB -q c02516
#BSUB -J pothole_part1
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=2GB]"
#BSUB -W 1:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

set -euo pipefail

cd "${LS_SUBCWD:-$(pwd)}"
source ../.venv/bin/activate

python src/visualize.py
python src/extract_proposals.py --workers "${LSB_DJOB_NUMPROC:-4}"
python src/evaluate_proposals.py
python src/prepare_proposals.py
