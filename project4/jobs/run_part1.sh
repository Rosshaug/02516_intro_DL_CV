#!/bin/bash
#BSUB -q c02516
#BSUB -J pothole_part1
#BSUB -app c02516_1g.10gb
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 12:00
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err

set -euo pipefail

cd ~/Documents/02516_Intro_DL_CV/02516_intro_DL_CV/project4
source ../.venv/bin/activate

python src/visualize.py
python src/extract_proposals.py --workers "${LSB_DJOB_NUMPROC:-4}"
python src/evaluate_proposals.py
python src/prepare_proposals.py
