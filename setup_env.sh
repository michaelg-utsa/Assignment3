#!/bin/bash
# setup_env.sh
# Run this once on ARC to create your conda environment.
# Usage: bash setup_env.sh

set -e  # exit on any error

ENV_NAME="llm_finetune"

echo "=== Setting up conda environment: $ENV_NAME ==="

# Load conda module if needed on ARC (uncomment if 'conda' isn't found)
# module load anaconda3

# Create environment
conda create -y -n $ENV_NAME python=3.10
conda activate $ENV_NAME

echo "=== Installing PyTorch with CUDA ==="
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "=== Installing HuggingFace + training libraries ==="
pip install \
    transformers \
    datasets \
    peft \
    trl \
    accelerate \
    bitsandbytes \
    sentencepiece \
    protobuf

echo "=== Installing evaluation libraries ==="
pip install \
    rouge-score \
    bert-score \
    evaluate \
    nltk

echo "=== Installing utility libraries ==="
pip install \
    pyyaml \
    tqdm \
    jsonschema \
    pandas \
    numpy \
    openai

echo "=== Saving requirements ==="
pip freeze > ~/assignment3/requirements.txt

echo ""
echo "=== Setup complete! Activate with: conda activate $ENV_NAME ==="
