#!/bin/bash
# nsys timeline + exact H2D bytes and copy/compute overlap for one config (src/overlap.py -> $RESULTS/overlap.jsonl).
#   bash scripts/profile.sh "sdxl planned 1024 3"
# Run the config's grid first: planner modes reuse its plan. Latency under nsys is inflated, so latency comes
# from the grid; this only adds bytes and overlap. Needs Nsight Systems (nsys) on PATH.
source "$(dirname "$0")/_env.sh"
command -v nsys >/dev/null || { echo "ERROR: nsys not found: install Nsight Systems (https://developer.nvidia.com/nsight-systems)"; exit 1; }
read M MODE R B L <<< "${1:?usage: scripts/profile.sh \"model mode res budget_gb [link]\"}"
L=${L:-1.0}; SUF=""; [ "$L" = 1.0 ] || SUF=_L$L
EXTRA=""
case $MODE in planned|planned_fill) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}${SUF}.json";;
                planned_noresid) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}${SUF}_noresid.json";;
                planned_nows) EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}${SUF}_nows.json";;
                adaptive) PSUF=""; [ "$L" = pageable ] && PSUF=$SUF
                          EXTRA="--plan $RESULTS/plans/${M}_multi_${B}${PSUF}.json";; esac
[ "$L" = 1.0 ] || EXTRA="$EXTRA --link $L --pcie $RESULTS/pcie.json"
OUT=$RESULTS/traces/${M}_${MODE}_${R}_${B}${SUF}
nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=true -o $OUT --force-overwrite true \
  python src/run_one.py $M $MODE $R $B $EXTRA --n 3 --profile --no-count --out $RESULTS/profile_runs.jsonl
nsys stats -r cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum,cuda_gpu_kern_sum --format csv -o $OUT $OUT.nsys-rep
python src/overlap.py $OUT.nsys-rep --out $RESULTS/overlap.jsonl
