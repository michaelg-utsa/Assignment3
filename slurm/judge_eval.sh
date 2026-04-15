#!/bin/bash
#SBATCH --job-name=judge_eval
#SBATCH --output=logs/judge_%j.out
#SBATCH --error=logs/judge_%j.err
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

echo "=== Starting judge evaluation ==="
python evaluate_judge.py --config config.yaml

echo "=== Job finished: $(date) ==="
