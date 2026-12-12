#!/bin/bash
#SBATCH --job-name=p23-nsys
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Timeline traces + exact H2D bytes and copy/compute overlap (src/overlap.py -> $RESULTS/overlap.jsonl).
#   one config:     sbatch --export=ALL,CFG="flux planned 1024 16" slurm/04_profile.sbatch
#   a whole grid:   sbatch --array=0-$(($(wc -l < configs/baselines.txt)-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/04_profile.sbatch
# Latency under nsys is inflated, so latency comes from 03_grid; this job only adds bytes and overlap.
source slurm/_env.sh
for m in nsight-systems nsight_systems nsys cuda; do command -v nsys >/dev/null && break; module load $m 2>/dev/null; done
command -v nsys >/dev/null || { echo "ERROR: nsys not found; ask your admins for the Nsight Systems module name"; exit 1; }
[ -n "$CFG" ] || [ -z "$CONFIG" ] || CFG="$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" $CONFIG)"
[ -n "$CFG" ] || { echo 'ERROR: pass --export=ALL,CFG="flux planned 1024 16" (or CONFIG=... with --array)'; exit 1; }
read M MODE R B L <<< "$CFG"
L=${L:-1.0}; SUF=""; [ "$L" = 1.0 ] || SUF=_L$L
mkdir -p $RESULTS/traces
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
