#!/bin/bash
#SBATCH --job-name=retrieval
set -eu
cd "${SLURM_SUBMIT_DIR}"
python -m experiments.run "${1:-configs/example.toml}"
