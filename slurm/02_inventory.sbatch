#!/bin/bash
#SBATCH --job-name=p23-inv
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# One job per (model, resolution). Unconstrained VRAM, no prefetch, synchronous timing.
source slurm/_env.sh
CASES=("sdxl 768" "sdxl 1024" "sdxl 1280" "flux 512" "flux 768" "flux 1024")
read M R <<< "${CASES[$SLURM_ARRAY_TASK_ID]}"
[[ " $MODELS " == *" $M "* ]] || { echo "skip $M (not in MODELS=\"$MODELS\" in config.sh)"; exit 0; }
python src/inventory.py --model $M --res $R --out $RESULTS/inventory/${M}_${R}.json
