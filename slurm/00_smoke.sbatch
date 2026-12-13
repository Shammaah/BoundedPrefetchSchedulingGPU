#!/bin/bash
#SBATCH --job-name=p23-smoke
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Checks the stack end-to-end on 2 prompts before you spend GPU hours.
source slurm/_env.sh
set -e
python src/preflight.py
python src/run_one.py sdxl resident 768 0   --n 2 --save-images $RESULTS/images/smoke_resident --out $RESULTS/smoke.jsonl
python src/run_one.py sdxl depth_1  768 0   --n 2 --save-images $RESULTS/images/smoke_depth1   --out $RESULTS/smoke.jsonl
python src/compare_images.py $RESULTS/images/smoke_resident $RESULTS/images/smoke_depth1
if [[ " $MODELS " == *" flux "* ]]; then
  python src/run_one.py flux group_block_stream 512 0 --n 2 --out $RESULTS/smoke.jsonl
fi
