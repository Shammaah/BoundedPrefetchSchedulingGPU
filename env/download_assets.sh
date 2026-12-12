#!/bin/bash
# Run on the LOGIN node (compute nodes are usually offline).   Usage: bash env/download_assets.sh
# ~45 GB into $HF_HOME (SDXL base fp32 safetensors ~13 GB, FLUX.1-schnell diffusers folders ~33 GB) + DiffusionDB metadata.
set -eo pipefail
source "$(dirname "$0")/../config.sh"
source "$PROJ/env/conda_init.sh"
conda activate "$ENV_MAIN"
python "$PROJ/src/download_assets.py"
