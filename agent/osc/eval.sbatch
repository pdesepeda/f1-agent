#!/bin/bash
#SBATCH --account=PJS0401
#SBATCH --job-name=f1-eval
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
module load miniconda3/24.1.2-py310
source activate f1llama
export HF_HUB_OFFLINE=1

# Base vs LoRA, same 200-question test set (data/plan_test.jsonl).
python evaluate.py --model base  --tag llama-base-full
python evaluate.py --model lora --adapter outputs/f1-lora --tag llama-lora-full
