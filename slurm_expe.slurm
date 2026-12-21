#!/bin/bash

#SBATCH --job-name=adapt_vf    # default job name; value can be overridden by sbatch --job-name
# GPU partition options:
##SBATCH -C v100-16g                 # GPU V100 16 Go
##SBATCH -C v100-32g                 # GPU V100 32 Go
##SBATCH --partition=gpu_p2          # GPU V100 32 Go partition
##SBATCH -C a100                     # GPU A100 80 Go partition
##SBATCH -C h100                     # GPU H100 80 Go partition
#SBATCH --nodes=1                    # single node
#SBATCH --ntasks-per-node=1          # one task per node
#SBATCH --gres=gpu:1                 # 1 GPU per node
#SBATCH --cpus-per-task=10           # 10 CPUs per task
#SBATCH --hint=nomultithread         # disable hyperthreading

#SBATCH --time=02:00:00              # maximum execution time (HH:MM:SS)
#SBATCH --qos=qos_gpu-t3
#SBATCH --output=logs/out_%j.log     # output log file
#SBATCH --error=logs/out_%j.log      # error log file
#SBATCH -A jrw@v100

# Cleanup and load modules
module purge
module load pytorch-gpu/py3/2.0.0

# Enable command echoing, repo root on PYTHONPATH, and unbuffered stdout/stderr
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}:${PYTHONPATH}"
export PYTHONUNBUFFERED=1
set -x

# First argument is the Python script (e.g., experiments/calibrate.py or experiments/train.py),
# followed by its CLI arguments.
SCRIPT="$1"
shift

stdbuf -oL -eL python -u "${SCRIPT}" "$@"

