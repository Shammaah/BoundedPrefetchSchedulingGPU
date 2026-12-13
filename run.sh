#!/bin/bash
# Runs the experiments on this machine's GPU, one after another, with a log per step in logs/.
# Grids resume: finished lines are recorded in logs/<grid>.done, so rerunning skips them.
#
#   bash run.sh check                        # smoke test, PCIe curve, inventory, then the 4 check runs
#   bash run.sh grid configs/baselines.txt   # one grid, line by line
#   bash run.sh all                          # check, the baselines, planned and pcie grids, traces, report
#   bash run.sh traces                       # nsys timelines: Diffusers' depth-1 prefetch vs our planner (needs nsys)
#   bash run.sh report                       # correctness + tables/plots into $RESULTS/report
#   bash run.sh status                       # how far each grid is, and failures
#   bash run.sh geneval                      # optional GenEval scores (needs: bash setup.sh --geneval)
#   bash run.sh profile "sdxl planned 1024 3"    # optional nsys trace + overlap for one config (needs nsys)
# Run it from inside tmux so it survives closing the terminal.
set -o pipefail
cd "$(dirname "$0")"
source config.sh
mkdir -p logs

job() {   # job <name> <command...>: run one step, log it, report ok / FAILED
  local name=$1; shift
  local log="logs/$name.log"
  printf '%s  %-40s ' "$(date +%H:%M:%S)" "$name"
  if "$@" > "$log" 2>&1; then echo "ok"; else echo "FAILED (see $log)"; return 1; fi
}

check() {
  job smoke bash scripts/smoke.sh
  job pcie bash scripts/pcie.sh
  for r in $SDXL_RES; do job "inventory-$r" bash scripts/inventory.sh $r; done
  local i=0
  while read -r line; do
    job "check-$i" env RUNS=$RESULTS/check.jsonl IMG_DIR=$RESULTS/check_images NPROMPTS=2 \
        bash scripts/run_config.sh "$line"
    i=$((i + 1))
  done < configs/check.txt
  echo "check runs:"; grep -o '"mode": "[^"]*"\|"status": "[^"]*"\|"error": "[^"]*"' "$RESULTS/check.jsonl" | paste - - | tail -n $i
}

grid() {
  local cfg=$1 name done n i line
  [ -f "$cfg" ] || { echo "no such config: $cfg (python src/make_configs.py writes them)"; return 1; }
  name=$(basename "$cfg" .txt); done="logs/$name.done"; touch "$done"
  n=$(grep -c . "$cfg")
  echo "== $cfg: $n runs, $(grep -c . "$done") already done ($NPROMPTS prompts each)"
  for i in $(seq 0 $((n - 1))); do
    grep -qx "$i" "$done" && continue
    line=$(sed -n "$((i + 1))p" "$cfg")
    if job "$name-$i" bash scripts/run_config.sh "$line"; then
      echo "$i" >> "$done"                   # OOM / infeasible are recorded results and count as done
    fi
  done
}

report() {
  source env/conda_init.sh && conda activate "$ENV_MAIN" || return 1
  python src/check_correctness.py "$RESULTS/images" --out "$RESULTS/correctness.csv"
  python src/collect.py "$RESULTS/runs.jsonl" --outdir "$RESULTS/report"
  echo "report: $RESULTS/report (start with summary.md; figures: notebooks/reproduce_report.ipynb)"
}

status() {
  local c name n d
  for c in configs/{baselines,planned,pcie}.txt; do
    name=$(basename "$c" .txt); n=$(grep -c . "$c" 2>/dev/null || echo 0)
    d=$( [ -f "logs/$name.done" ] && grep -c . "logs/$name.done" || echo 0)
    printf '%-10s %4s / %s\n' "$name" "$d" "$n"
  done
  [ -f "$RESULTS/runs.jsonl" ] && echo "runs.jsonl by status:" && grep -o '"status": "[^"]*"' "$RESULTS/runs.jsonl" | sort | uniq -c
  local bad=$(grep -l "Traceback" logs/*.log 2>/dev/null | head -5)
  [ -n "$bad" ] && echo "logs with a Python error:" && echo "$bad"
  return 0
}

traces() {   # timelines for deliverable 3: Diffusers' stream prefetch (depth 1) vs the planner, same resolution and budget
  command -v nsys >/dev/null || { echo "traces skipped: nsys not found (install Nsight Systems, then: bash run.sh traces)"; return 0; }
  local R=$(echo $SDXL_RES | awk '{print $NF}') B=$(echo $P23_BUDGETS | awk '{print ($2 != "" ? $2 : $1)}') mode
  for mode in group_block_stream planned; do
    job "profile-sdxl_${mode}_${R}_${B}" bash scripts/profile.sh "sdxl $mode $R $B"
  done
  echo "traces: $RESULTS/traces/*.nsys-rep (open in Nsight Systems); overlap numbers: $RESULTS/overlap.jsonl"
}

geneval() {   # GenEval on LIMIT prompts: the reference and the planner at the largest resolution, largest budget
  local R=$(echo $SDXL_RES | awk '{print $NF}') B=$(echo $P23_BUDGETS | awk '{print $1}') ref=resident cfg run
  [ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -lt 12000 ] && ref=sequential
  for cfg in "sdxl $ref $R 0" "sdxl planned $R $B"; do
    run=$(echo $cfg | tr ' ' _)
    job "geneval-gen-$run" bash scripts/geneval_gen.sh "$cfg" && job "geneval-eval-$run" bash scripts/geneval_eval.sh "$run"
    tail -n 3 "$RESULTS/geneval/$run/summary.txt" 2>/dev/null
  done
}

case "${1:-}" in
  check) check ;;
  grid) grid "$2" ;;
  all) check && for c in baselines planned pcie; do grid "configs/$c.txt"; done; traces; report ;;
  traces) traces ;;
  report) report ;;
  status) status ;;
  geneval) geneval ;;
  profile) job "profile" bash scripts/profile.sh "$2" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
