#!/bin/bash
#SBATCH --job-name=metrics_eval
#SBATCH --output=logs/metrics_%j.out
#SBATCH --error=logs/metrics_%j.err
#SBATCH --partition=compute1
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

echo "=== Job started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
echo "Job ID: $SLURM_JOB_ID"

source ~/.bashrc
conda activate llm_finetune

cd /work/vkr444/assignment3
mkdir -p logs outputs

echo "=== Starting metrics evaluation ==="
python evaluate_metrics.py --config config.yaml

echo "=== Job finished: $(date) ==="
