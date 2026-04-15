#!/bin/bash
# slurm/generate_teacher_data.sh
#
# SLURM batch script for generating the teacher JSON dataset.
# This loads Llama 3.1 70B and runs imitation learning data generation.
# Run this BEFORE stage1_train.sh.
#
# Submit with: sbatch slurm/generate_teacher_data.sh

#SBATCH --job-name=teacher_gen
#SBATCH --output=logs/teacher_gen_%j.out
#SBATCH --error=logs/teacher_gen_%j.err
#SBATCH --partition=compute1                  # No GPU needed — teacher runs via API
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

echo "=== Teacher data generation started: $(date) ==="
echo "Node: $SLURMD_NODENAME"
echo "Job ID: $SLURM_JOB_ID"

module load cuda/12.1 2>/dev/null || echo "CUDA module not found"

source ~/.bashrc
conda activate llm_finetune

cd ~/assignment3
mkdir -p logs data

echo "=== Generating teacher JSON dataset via UTSA API ==="
python data/generate_teacher_json.py --config config.yaml

echo "=== Generation finished: $(date) ==="
