#!/bin/bash
# Scores GenEval images in the geneval env.   bash scripts/geneval_eval.sh sdxl_planned_1024_3
export USE_ENV=geneval; source "$(dirname "$0")/_env.sh"
RUN=${1:?usage: scripts/geneval_eval.sh <run folder name, e.g. sdxl_planned_1024_3>}
IMG=$RESULTS/geneval/$RUN
[ -d "$IMG" ] || { echo "ERROR: $IMG not found (run scripts/geneval_gen.sh first)"; exit 1; }
python $GENEVAL_DIR/evaluation/evaluate_images.py $IMG --outfile $IMG/results.jsonl --model-path $DET_DIR
python $GENEVAL_DIR/evaluation/summary_scores.py $IMG/results.jsonl | tee $IMG/summary.txt
