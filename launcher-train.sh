#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=acc_training
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=mame-cnn-gpu
#SBATCH --chdir=/home/nct/nct01062/P1-DL
#SBATCH --output=mame-cnn-gpu_%j.out
#SBATCH --error=mame-cnn-gpu_%j.err

#SBATCH --export=ALL
#SBATCH --requeue

set -Eeuo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"

mkdir -p results models

on_error() {
    status=$?
    echo "ERROR: training failed at line ${BASH_LINENO[0]} (exit ${status})" >&2
    exit "$status"
}
trap on_error ERR

echo "Job ${SLURM_JOB_ID:-local} started on $(hostname) at $(date)"
echo "Project directory: $PROJECT_DIR"
echo "Allocated GPUs: ${CUDA_VISIBLE_DEVICES:-not reported}"

module purge
module load miniforge
module load cuda/12.6
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepLearning

python -u - <<'PY'
import torch
print(f"Python torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; refusing to start the GPU training job")
print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

export MPLBACKEND=Agg

# Train the models
echo "======================================"
echo "STEP 1: TRAINING"
echo "======================================"

python -u main.py --architecture non_standard_cnn

echo "Training completed."

# Evaluate the models
echo "======================================"
echo "STEP 2: EVALUATING MODELS"
echo "======================================"

python -u evaluate.py --architecture non_standard_cnn

echo "Evaluation completed."

# Generate plots
echo "======================================"
echo "STEP 3: GENERATING PLOTS"
echo "======================================"

python -u plot_results.py --architecture non_standard_cnn

echo "Plots generated."

# Finish
echo "======================================"
echo "ALL TASKS COMPLETED SUCCESSFULLY"
echo "Date: $(date)"
echo "======================================"

echo "Generated files:"
echo "Models:"
ls -lhR models/

echo "Results:"
ls -lhR results/