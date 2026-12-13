#!/bin/bash
# One-time setup on a local Ubuntu machine with one NVIDIA GPU (no SLURM). Run from the repo root:
#   bash env/setup_local.sh                    # main env, SDXL weights, prompts, configs, tests, preflight
#   WITH_GENEVAL=1 bash env/setup_local.sh     # also the GenEval env (+~10 GB; only for GenEval scores)
# Safe to re-run: every step skips what is already done.
set -eo pipefail
cd "$(dirname "$0")/.."
step() { echo; echo "=== $*"; }

step "GPU"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver first (sudo ubuntu-drivers install)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')

step "config.local.sh"
if [ -f config.local.sh ]; then
  echo "kept the existing config.local.sh"
elif [ "${VRAM_MB:-0}" -le 6144 ]; then
  cp profiles/laptop-4gb.sh config.local.sh; echo "created from profiles/laptop-4gb.sh (${VRAM_MB} MiB GPU)"
else
  echo "no profile for a ${VRAM_MB} MiB GPU: copying profiles/laptop-4gb.sh; edit P23_BUDGETS / SDXL_RES in config.local.sh"
  cp profiles/laptop-4gb.sh config.local.sh
fi
source config.sh
echo "MODELS=$MODELS  dtype=$P23_DTYPE  SDXL_RES=$SDXL_RES  budgets=$P23_BUDGETS  WORK=$WORK"
mkdir -p "$WORK" "$RESULTS" logs

step "disk"
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
echo "${FREE_GB} GB free under $WORK"
[ "$FREE_GB" -ge 25 ] || echo "WARNING: under 25 GB free (envs ~8 GB, SDXL ~7 GB, results several GB)"

step "conda"
source env/conda_init.sh 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "installing Miniforge into ~/miniforge3"
  curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"; rm -f /tmp/miniforge.sh
  source env/conda_init.sh
fi
conda --version

step "envs (first time ~10-20 min)"
bash env/setup_env.sh main
[ "${WITH_GENEVAL:-0}" = 1 ] && bash env/setup_env.sh geneval

step "models + prompt metadata"
bash env/download_assets.sh

conda activate "$ENV_MAIN"
step "prompts"
if [ -s configs/diffusiondb_subset.jsonl ]; then echo "configs/diffusiondb_subset.jsonl already there"
else python src/prepare_prompts.py --parquet "$WORK/diffusiondb/metadata.parquet"; fi

step "configs (budgets $P23_BUDGETS)"
python src/make_configs.py

step "unit tests"
python -m unittest discover -s tests

step "preflight"
python src/preflight.py

cat <<'EOF'

Setup done. Next (inside tmux so it survives closing the terminal):
  tmux new -s p23
  bash run_local.sh check      # smoke, PCIe, inventory, 4 check runs: every line must say "ok"
  bash run_local.sh all        # every grid (resumable), then the report
  bash run_local.sh status     # progress at any time (also from another terminal)
EOF
