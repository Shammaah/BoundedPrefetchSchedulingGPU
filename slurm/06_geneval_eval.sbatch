#!/bin/bash
#SBATCH --job-name=p23-geval
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#   sbatch --export=ALL,RUN=sdxl_planned_1024_12 slurm/06_geneval_eval.sbatch
export USE_ENV=geneval; source slurm/_env.sh
[ -n "$RUN" ] || { echo "ERROR: pass --export=ALL,RUN=sdxl_planned_1024_12"; exit 1; }
IMG=$RESULTS/geneval/$RUN
[ -d "$IMG" ] || { echo "ERROR: $IMG not found (run 05_geneval_gen first)"; exit 1; }
python $GENEVAL_DIR/evaluation/evaluate_images.py $IMG --outfile $IMG/results.jsonl --model-path $DET_DIR
python $GENEVAL_DIR/evaluation/summary_scores.py $IMG/results.jsonl | tee $IMG/summary.txt
