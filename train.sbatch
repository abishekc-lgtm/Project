#!/bin/bash
#SBATCH --job-name=cyclegan_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24-00:00:00
#SBATCH --output=logs/output_%j.log
#SBATCH --error=logs/error_%j.log

set -e

# Create logs folder
# mkdir -p logs

# Load environment
. ~/abishek_env/bin/activate

# Debug info
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

# Go to project
cd ~/Project

# Run training
# python src/train.py
python src/train.py --resume checkpoints2/cyclegan_epoch_45.pth
