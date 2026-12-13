#!/bin/bash
# GenEval images for one config (resumable). LIMIT = number of GenEval prompts (0 = all 553), SAMPLES per prompt.
#   bash scripts/geneval_gen.sh "sdxl planned 1024 3"
source "$(dirname "$0")/_env.sh"
read M MODE R B <<< "${1:?usage: scripts/geneval_gen.sh \"model mode res budget_gb\"}"
EXTRA=""
case $MODE in planned|planned_fill) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}.json";;
                planned_noresid) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}_noresid.json";;
                planned_nows) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}_nows.json";;
                adaptive) EXTRA="--plan $RESULTS/plans/${M}_multi_${B}.json";; esac
python src/gen_geneval.py $M $MODE $R $B $EXTRA --meta $GENEVAL_DIR/prompts/evaluation_metadata.jsonl \
  --samples ${SAMPLES:-1} --limit ${LIMIT:-50} --outdir $RESULTS/geneval/${M}_${MODE}_${R}_${B}
