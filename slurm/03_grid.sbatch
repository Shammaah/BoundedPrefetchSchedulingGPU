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
# Job array over a config file, one line per job: "model mode res budget_gb [link]".
#   sbatch --array=0-$(($(wc -l < configs/baselines.txt)-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/03_grid.sbatch
#   sbatch --array=0-$(($(wc -l < configs/planned.txt)-1))%4   --export=ALL,CONFIG=configs/planned.txt   slurm/03_grid.sbatch
#   sbatch --array=0-$(($(wc -l < configs/pcie.txt)-1))%4      --export=ALL,CONFIG=configs/pcie.txt      slurm/03_grid.sbatch
# Optional overrides (e.g. for configs/check.txt): RUNS=<jsonl>, IMG_DIR=<dir>, NPROMPTS=<n>.
source slurm/_env.sh
[ -n "$CONFIG" ] || { echo "ERROR: pass --export=ALL,CONFIG=configs/baselines.txt (or planned.txt)"; exit 1; }
RUNS=${RUNS:-$RESULTS/runs.jsonl}; IMG_DIR=${IMG_DIR:-$RESULTS/images}; NPROMPTS=${NPROMPTS:-10}
read M MODE R B L <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $CONFIG)"
L=${L:-1.0}                                   # PCIe link: 1.0 (measured), 0.5 / 0.25 (emulated), pageable
PARGS=(--host-gb ${HOST_GB:-48}); SUF=""
PARGS+=(--headroom-gb ${HEADROOM_GB:-1.0})     # VRAM safety reserve of the planner (config.sh)
case $L in
  1.0) ;;
  pageable) PARGS=(--host-gb 0 --headroom-gb ${HEADROOM_GB:-1.0}); SUF=_Lpageable ;;      # host budget 0 -> planner chooses pageable copies
  *) [ "$MODE" = adaptive ] || PARGS+=(--bw-scale $L); SUF=_L$L ;;   # adaptive: nominal plan, learns the link
esac
EXTRA=""
ABL=""                                        # planner ablations get their own plan file
case $MODE in planned_noresid) PARGS+=(--no-residency); ABL=_noresid ;; planned_nows) PARGS+=(--no-workspace); ABL=_nows ;; esac
if [[ "$MODE" == planned* ]] || [ "$MODE" = adaptive ]; then
  if [ "$MODE" = adaptive ]; then   # one multi-resolution plan per model and budget, from all its inventories
    PSUF=$SUF; [ "$L" = pageable ] || PSUF=""   # emulated slow link: reuse the nominal plan
    PLAN=$RESULTS/plans/${M}_multi_${B}${PSUF}.json; INV=$(ls $RESULTS/inventory/${M}_*.json)
  else
    PLAN=$RESULTS/plans/${M}_${R}_${B}${SUF}${ABL}.json; INV=$RESULTS/inventory/${M}_${R}.json
  fi
  mkdir -p $RESULTS/plans
  python src/planner.py --inventory $INV --pcie $RESULTS/pcie.json \
         --vram-gb $B "${PARGS[@]}" --out $PLAN.$SLURM_JOB_ID && mv $PLAN.$SLURM_JOB_ID $PLAN || {   # infeasible plan is a result, not a crash
    python -c "import sys; sys.path.insert(0, 'src'); from jsonl import append; append('$RUNS', dict(model='$M', mode='$MODE', res='$R', budget_gb=$B, link='$L', status='infeasible', job='$SLURM_JOB_ID'))"
    exit 0; }
  EXTRA="--plan $PLAN"
fi
[ "$L" = 1.0 ] || EXTRA="$EXTRA --link $L --pcie $RESULTS/pcie.json"
python src/run_one.py $M $MODE $R $B $EXTRA --n $NPROMPTS --host-gb ${HOST_GB:-48} \
       --save-images $IMG_DIR/${M}_${MODE}_${R}_${B}${SUF} --out $RUNS
