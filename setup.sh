#!/bin/bash
# One-time setup on a Linux machine with one NVIDIA GPU. Run from the repo root (needs internet, ~30-40 min):
#   bash setup.sh              # conda env, SDXL weights, prompts, configs, unit tests, preflight
#   bash setup.sh --geneval    # also the GenEval env (+~10 GB; only for the optional GenEval scores)
# Safe to re-run: every step skips what is already done.
set -eo pipefail
cd "$(dirname "$0")"
step() { echo; echo "=== $*"; }

step "GPU"
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver first (sudo ubuntu-drivers install)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

source config.sh
echo "dtype=$P23_DTYPE  resolutions=$SDXL_RES  budgets=$P23_BUDGETS GB  data=$WORK"
mkdir -p "$WORK" "$RESULTS" logs

step "disk"
FREE_GB=$(df -BG --output=avail "$WORK" | tail -1 | tr -dc 0-9)
echo "${FREE_GB} GB free under $WORK"
[ "$FREE_GB" -ge 25 ] || echo "WARNING: under 25 GB free (conda env ~8 GB, SDXL ~7 GB, results several GB)"

step "conda"
source env/conda_init.sh 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
  echo "installing Miniforge into ~/miniforge3"
  TMP=$(mktemp -d)
  curl -fsSL -o "$TMP/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$TMP/miniforge.sh" -b -p "$HOME/miniforge3"; rm -rf "$TMP"
  source env/conda_init.sh
fi
conda --version

step "conda env (first time ~10-20 min)"
bash env/setup_env.sh main
[ "${1:-}" = --geneval ] && bash env/setup_env.sh geneval

conda activate "$ENV_MAIN"
step "SDXL weights + prompt metadata"
python src/download_assets.py

step "prompts"
if [ -s configs/diffusiondb_subset.jsonl ]; then echo "configs/diffusiondb_subset.jsonl already there"
else python src/prepare_prompts.py --parquet "$WORK/diffusiondb/metadata.parquet"; fi

step "experiment grids"
python src/make_configs.py

step "unit tests"
python -m unittest discover -s tests

step "preflight"
python src/preflight.py

cat <<'EOF'

Setup done. Next (inside tmux, so closing the terminal does not stop the runs):
  tmux new -s p23
  bash run.sh check      # smoke test, PCIe curve, inventory, 4 check runs: every line must say "ok"
  bash run.sh all        # every grid (resumable), then the report
  bash run.sh status     # progress at any time, from any terminal
EOF
