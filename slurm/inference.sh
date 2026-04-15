#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --output=logs/inference_%j.out
#SBATCH --error=logs/inference_%j.err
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
mkdir -p logs outputs

echo "=== Starting inference ==="
python inference.py --config config.yaml

echo "=== Job finished: $(date) ==="
