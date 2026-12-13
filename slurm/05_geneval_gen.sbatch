#!/bin/bash
#SBATCH --job-name=p23-ggen
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# 553 GenEval prompts x SAMPLES images, split over 10 array tasks (resumable).
#   sbatch --export=ALL,CFG="sdxl resident 1024 0" slurm/05_geneval_gen.sbatch
#   sbatch --export=ALL,CFG="sdxl planned 1024 12" slurm/05_geneval_gen.sbatch
source slurm/_env.sh
[ -n "$CFG" ] || { echo 'ERROR: pass --export=ALL,CFG="sdxl resident 1024 0"'; exit 1; }
read M MODE R B <<< "$CFG"
EXTRA=""
case $MODE in planned|planned_fill) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}.json";;
                planned_noresid) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}_noresid.json";;
                planned_nows) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}_nows.json";;
                adaptive) EXTRA="--plan $RESULTS/plans/${M}_multi_${B}.json";; esac
python src/gen_geneval.py $M $MODE $R $B $EXTRA --meta $GENEVAL_DIR/prompts/evaluation_metadata.jsonl \
  --samples ${SAMPLES:-4} --shard ${SLURM_ARRAY_TASK_ID:-0} --nshards ${NSHARDS:-10} --limit ${LIMIT:-0} \
  --outdir $RESULTS/geneval/${M}_${MODE}_${R}_${B}
