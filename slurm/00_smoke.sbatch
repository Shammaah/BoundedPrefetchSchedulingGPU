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
R=$(echo ${SDXL_RES:-768} | awk '{print $1}')      # smallest configured resolution: quickest
IMG=$RESULTS/images; rm -rf $IMG/smoke_*
python src/run_one.py sdxl resident $R 0 --n 2 --no-count --save-images $IMG/smoke_resident --out $RESULTS/smoke.jsonl
REF=smoke_resident
if ! ls $IMG/smoke_resident/*.png >/dev/null 2>&1; then  # small GPU: SDXL never fits resident (recorded as oom)
  echo "SDXL does not fit resident on this GPU: sequential offload is the reference"
  python src/run_one.py sdxl sequential $R 0 --n 2 --no-count --save-images $IMG/smoke_sequential --out $RESULTS/smoke.jsonl
  REF=smoke_sequential
fi
python src/run_one.py sdxl depth_1 $R 0 --n 2 --save-images $IMG/smoke_depth1 --out $RESULTS/smoke.jsonl
python src/compare_images.py $IMG/$REF $IMG/smoke_depth1
grep -o '"mode": "[^"]*"\|"status": "[^"]*"\|"error": "[^"]*"\|"ring_overflow": [0-9.]*' $RESULTS/smoke.jsonl | tail -9
if [[ " $MODELS " == *" flux "* ]]; then
  python src/run_one.py flux group_block_stream 512 0 --n 2 --out $RESULTS/smoke.jsonl
fi
