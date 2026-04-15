#!/bin/bash
# slurm/stage1_train.sh
#
# SLURM batch script for Stage 1: Alpaca QLoRA fine-tuning.
# Submit with: sbatch slurm/stage1_train.sh
#
# IMPORTANT: Check the correct partition name on UTSA ARC first by running:
#   sinfo
# Then update --partition below accordingly.

#SBATCH --job-name=stage1_alpaca
#SBATCH --output=logs/stage1_%j.out
#SBATCH --error=logs/stage1_%j.err
#SBATCH --partition=gpu1v100                  # ← verify this with: sinfo
#SBATCH --gres=gpu:1                     # request 1 GPU
#SBATCH --time=06:00:00                  # max 6 hours
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
echo "Job ID: $SLURM_JOB_ID"

# Load modules (adjust module names to match what UTSA ARC has)
module load cuda/12.1 2>/dev/null || echo "CUDA module not found, relying on conda env"

# Activate conda environment
source ~/.bashrc
conda activate llm_finetune

# Navigate to project directory
cd /work/vkr444/assignment3

# Make sure log directory exists
mkdir -p logs

echo "=== Environment info ==="
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo "=== Preparing Alpaca data ==="
python data/prepare_alpaca.py --config config.yaml

echo "=== Starting Stage 1 training ==="
python train_stage1.py --config config.yaml

echo "=== Job finished: $(date) ==="
