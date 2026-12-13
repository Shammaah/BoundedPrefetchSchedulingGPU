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
CASES=(); for r in ${SDXL_RES:-768 1024 1280}; do CASES+=("sdxl $r"); done
CASES+=("flux 512" "flux 768" "flux 1024")       # 6 tasks with the default 3 SDXL resolutions
[ "$SLURM_ARRAY_TASK_ID" -lt "${#CASES[@]}" ] || { echo "no case for task $SLURM_ARRAY_TASK_ID"; exit 0; }
read M R <<< "${CASES[$SLURM_ARRAY_TASK_ID]}"
[[ " $MODELS " == *" $M "* ]] || { echo "skip $M (not in MODELS=\"$MODELS\" in config.sh)"; exit 0; }
python src/inventory.py --model $M --res $R --out $RESULTS/inventory/${M}_${R}.json
