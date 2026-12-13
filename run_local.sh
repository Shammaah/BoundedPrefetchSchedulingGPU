#!/bin/bash
# Run the experiments on ONE local NVIDIA GPU machine without SLURM (e.g. a workstation or laptop on Ubuntu).
# It runs the same job scripts as the cluster, one after another, with logs in logs/local-*.log.
# Grids resume: finished lines are recorded in logs/local-<config>.done, so rerunning skips them.
#
#   bash run_local.sh check                       # smoke test, PCIe curve, inventory, then the 4 check runs
#   bash run_local.sh grid configs/baselines.txt  # one config file, line by line   (NPROMPTS=5 bash ... for fewer prompts)
#   bash run_local.sh all                         # check, then baselines, planned and pcie grids
#   bash run_local.sh profile "sdxl planned 1024 8"   # nsys trace + overlap for one config (needs nsys)
# Run it from the repo root, inside tmux so it survives closing the terminal.
set -o pipefail
cd "$(dirname "$0")"
[ -f config.sh ] || { echo "run from the repo root"; exit 1; }
source config.sh
mkdir -p logs
export SLURM_JOB_ID=${SLURM_JOB_ID:-local$$}

job() {   # job <name> <script> [env assignments...]: run one job script, log it, report ok / FAILED
  local name=$1 script=$2; shift 2
  local log="logs/local-$name.log"
  printf '%s  %-40s ' "$(date +%H:%M:%S)" "$name"
  if env "$@" bash "$script" > "$log" 2>&1; then echo "ok"; else echo "FAILED (see $log)"; return 1; fi
}

check() {
  job smoke slurm/00_smoke.sbatch
  job pcie slurm/01_pcie.sbatch
  for i in 0 1 2 3 4 5; do job "inventory-$i" slurm/02_inventory.sbatch SLURM_ARRAY_TASK_ID=$i; done
  n=$(grep -c . configs/check.txt)
  for i in $(seq 0 $((n - 1))); do
    job "check-$i" slurm/03_grid.sbatch SLURM_ARRAY_TASK_ID=$i CONFIG=configs/check.txt \
        RUNS=$RESULTS/check.jsonl IMG_DIR=$RESULTS/check_images NPROMPTS=2
  done
  echo "check runs:"; grep -o '"mode": "[^"]*"\|"status": "[^"]*"\|"error": "[^"]*"' "$RESULTS/check.jsonl" | paste - - | tail -n "$n"
}

grid() {
  local cfg=$1 name done n
  [ -f "$cfg" ] || { echo "no such config: $cfg"; return 1; }
  name=$(basename "$cfg" .txt); done="logs/local-$name.done"; touch "$done"
  n=$(grep -c . "$cfg")
  echo "== $cfg: $n runs, $(grep -c . "$done") already done (NPROMPTS=${NPROMPTS:-10})"
  for i in $(seq 0 $((n - 1))); do
    grep -qx "$i" "$done" && continue
    if job "$name-$i" slurm/03_grid.sbatch SLURM_ARRAY_TASK_ID=$i CONFIG="$cfg" NPROMPTS=${NPROMPTS:-10}; then
      echo "$i" >> "$done"                   # OOM / infeasible are recorded results and count as done
    fi
  done
}

case "${1:-}" in
  check) check ;;
  grid) grid "$2" ;;
  all) check && for c in baselines planned pcie; do grid "configs/$c.txt"; done ;;
  profile) job "profile" slurm/04_profile.sbatch CFG="$2" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
