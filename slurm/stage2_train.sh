#!/bin/bash
#SBATCH --job-name=stage2_json
#SBATCH --output=logs/stage2_%j.out
#SBATCH --error=logs/stage2_%j.err
#SBATCH --partition=gpu1v100
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
echo "Job ID: $SLURM_JOB_ID"

source ~/.bashrc
conda activate llm_finetune

cd /work/vkr444/assignment3
mkdir -p logs

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo "=== Starting Stage 2 training ==="
python train_stage2.py --config config.yaml

echo "=== Job finished: $(date) ==="
