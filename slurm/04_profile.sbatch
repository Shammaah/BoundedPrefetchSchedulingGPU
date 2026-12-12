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
# Timeline traces + exact H2D bytes and copy/compute overlap for chosen configs.
#   sbatch --export=ALL,CFG="flux planned 1024 16" slurm/04_profile.sbatch
source slurm/_env.sh
for m in nsight-systems nsight_systems nsys cuda; do command -v nsys >/dev/null && break; module load $m 2>/dev/null; done
command -v nsys >/dev/null || { echo "ERROR: nsys not found; ask your admins for the Nsight Systems module name"; exit 1; }
[ -n "$CFG" ] || { echo 'ERROR: pass --export=ALL,CFG="flux planned 1024 16"'; exit 1; }
read M MODE R B <<< "$CFG"
mkdir -p $RESULTS/traces
EXTRA=""; [ "$MODE" = planned ] && EXTRA="--plan $RESULTS/plans/${M}_${R}_${B}.json"
OUT=$RESULTS/traces/${M}_${MODE}_${R}_${B}
nsys profile -t cuda,nvtx,osrt --cuda-memory-usage=true -o $OUT --force-overwrite true \
  python src/run_one.py $M $MODE $R $B $EXTRA --n 2 --profile --out $RESULTS/profile_runs.jsonl
nsys stats -r cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum,cuda_gpu_kern_sum --format csv -o $OUT $OUT.nsys-rep
