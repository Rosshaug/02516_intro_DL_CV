#!/bin/sh
# Re-evaluate every saved checkpoint under the report protocol and rebuild the tables. No training.
# A few minutes on one GPU slice. Submit from the project3 directory:
#   mkdir -p logs && bsub -app c02516_1g.10gb < jobscripts/eval.sh
# Uses ../.venv unless VENV is set, e.g.  VENV=/dtu/blackhole/xx/user/venv bsub ... < jobscripts/eval.sh
#BSUB -q c02516
#BSUB -J eval_ckpt
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -W 0:30
#BSUB -oo logs/eval.out
#BSUB -eo logs/eval.err

VENV=${VENV:-../.venv}
"$VENV/bin/python" evaluate_checkpoints.py --diagnose --sweep && "$VENV/bin/python" make_tables.py
