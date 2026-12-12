#!/bin/bash
#SBATCH --job-name=p23-grid
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
# Job array over a config file, one line per job: "model mode res budget_gb".
#   sbatch --array=0-$(($(wc -l < configs/baselines.txt)-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/03_grid.sbatch
#   sbatch --array=0-$(($(wc -l < configs/planned.txt)-1))%4   --export=ALL,CONFIG=configs/planned.txt   slurm/03_grid.sbatch
source slurm/_env.sh
[ -n "$CONFIG" ] || { echo "ERROR: pass --export=ALL,CONFIG=configs/baselines.txt (or planned.txt)"; exit 1; }
read M MODE R B <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $CONFIG)"
EXTRA=""
if [ "$MODE" = planned ] || [ "$MODE" = planned_fill ] || [ "$MODE" = adaptive ]; then
  if [ "$MODE" = adaptive ]; then   # one multi-resolution plan per model and budget, from all its inventories
    PLAN=$RESULTS/plans/${M}_multi_${B}.json; INV=$(ls $RESULTS/inventory/${M}_*.json)
  else
    PLAN=$RESULTS/plans/${M}_${R}_${B}.json; INV=$RESULTS/inventory/${M}_${R}.json
  fi
  mkdir -p $RESULTS/plans
  python src/planner.py --inventory $INV --pcie $RESULTS/pcie.json \
         --vram-gb $B --host-gb ${HOST_GB:-48} --out $PLAN.$SLURM_JOB_ID && mv $PLAN.$SLURM_JOB_ID $PLAN || {   # infeasible plan is a result, not a crash
    python -c "import sys; sys.path.insert(0, 'src'); from jsonl import append; append('$RESULTS/runs.jsonl', dict(model='$M', mode='$MODE', res='$R', budget_gb=$B, status='infeasible', job='$SLURM_JOB_ID'))"
    exit 0; }
  EXTRA="--plan $PLAN"
fi
python src/run_one.py $M $MODE $R $B $EXTRA --n 10 --host-gb ${HOST_GB:-48} \
       --save-images $RESULTS/images/${M}_${MODE}_${R}_${B} --out $RESULTS/runs.jsonl
