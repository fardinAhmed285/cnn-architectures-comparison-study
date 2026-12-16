#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=acc_training
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=mame-efficientnet
#SBATCH --chdir=/home/nct/nct01062/P1-DL
#SBATCH --output=efficientnet_%j.out
#SBATCH --error=efficientnet_%j.err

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

# Use locally copied pretrained weights.
WEIGHTS_FILE="$PROJECT_DIR/efficientnet_b0_rwightman-7f5810bc.pth"

if [[ ! -f "$WEIGHTS_FILE" ]]; then
    echo "ERROR: EfficientNet-B0 pretrained weights not found:"
    echo "$WEIGHTS_FILE"
    exit 1
fi

# Verify GPU and dependencies.
python -u - <<'PY'
import torch
import torchvision

print(f"PyTorch: {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Stopping.")

print(f"GPU: {torch.cuda.get_device_name(0)}")
PY

export MPLBACKEND=Agg

# STEP 1: Train EfficientNet-B0
echo "======================================"
echo "STEP 1: TRAINING EFFICIENTNET-B0"
echo "======================================"

python -u train_efficientnet.py \
    --epochs 60 \
    --batch-size 32 \
    --num-workers 8 \
    --patience 7 \
    --min-delta 0.002

# STEP 2: Evaluate EfficientNet-B0
echo "======================================"
echo "STEP 2: EVALUATING EFFICIENTNET-B0"
echo "======================================"

python -u evaluate.py

# STEP 3: Generate EfficientNet-B0 plots
echo "======================================"
echo "STEP 3: GENERATING EFFICIENTNET PLOTS"
echo "======================================"

python -u plot_results.py

echo "======================================"
echo "EFFICIENTNET-B0 COMPLETED"
echo "Date: $(date)"
echo "======================================"

echo "Generated model:"
ls -lh models/efficientnet_b0/

echo "Generated results:"
ls -lhR results/efficientnet_b0/
