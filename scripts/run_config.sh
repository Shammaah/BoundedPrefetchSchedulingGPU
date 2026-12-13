#!/bin/bash
# Runs ONE experiment from a config line "model mode res budget_gb [link]" (plans it first for planner modes).
#   bash scripts/run_config.sh "sdxl planned 1024 3"
# Optional environment: RUNS=<jsonl> IMG_DIR=<dir> NPROMPTS=<n> (defaults: $RESULTS/runs.jsonl, $RESULTS/images, 3)
source "$(dirname "$0")/_env.sh"
read M MODE R B L <<< "${1:?usage: scripts/run_config.sh \"model mode res budget_gb [link]\"}"
RUNS=${RUNS:-$RESULTS/runs.jsonl}; IMG_DIR=${IMG_DIR:-$RESULTS/images}; NPROMPTS=${NPROMPTS:-3}
L=${L:-1.0}                                   # PCIe link: 1.0 (measured), 0.5 / 0.25 (emulated), pageable
PARGS=(--host-gb $HOST_GB --headroom-gb $HEADROOM_GB); SUF=""
case $L in
  1.0) ;;
  pageable) PARGS=(--host-gb 0 --headroom-gb $HEADROOM_GB); SUF=_Lpageable ;;  # host budget 0 -> pageable copies
  *) [ "$MODE" = adaptive ] || PARGS+=(--bw-scale $L); SUF=_L$L ;;   # adaptive: nominal plan, learns the link
esac
EXTRA=""
ABL=""                                        # planner ablations get their own plan file
case $MODE in planned_noresid) PARGS+=(--no-residency); ABL=_noresid ;; planned_nows) PARGS+=(--no-workspace); ABL=_nows ;; esac
if [[ "$MODE" == planned* ]] || [ "$MODE" = adaptive ]; then
  if [ "$MODE" = adaptive ]; then   # one multi-resolution plan per budget, from all inventories
    PSUF=$SUF; [ "$L" = pageable ] || PSUF=""   # emulated slow link: reuse the nominal plan
    PLAN=$RESULTS/plans/${M}_multi_${B}${PSUF}.json; INV=$(ls $RESULTS/inventory/${M}_*.json)
  else
    PLAN=$RESULTS/plans/${M}_${R}_${B}${SUF}${ABL}.json; INV=$RESULTS/inventory/${M}_${R}.json
  fi
  python src/planner.py --inventory $INV --pcie $RESULTS/pcie.json \
         --vram-gb $B "${PARGS[@]}" --out $PLAN.tmp$$ && mv $PLAN.tmp$$ $PLAN || {   # infeasible plan is a result, not a crash
    rm -f $PLAN.tmp$$
    python -c "import sys; sys.path.insert(0, 'src'); from jsonl import append; append('$RUNS', dict(model='$M', mode='$MODE', res='$R', budget_gb=$B, link='$L', status='infeasible'))"
    exit 0; }
  EXTRA="--plan $PLAN"
fi
[ "$L" = 1.0 ] || EXTRA="$EXTRA --link $L --pcie $RESULTS/pcie.json"
python src/run_one.py $M $MODE $R $B $EXTRA --n $NPROMPTS --host-gb $HOST_GB \
       --save-images $IMG_DIR/${M}_${MODE}_${R}_${B}${SUF} --out $RUNS
