# Settings for every script. The defaults are for a 4 GB NVIDIA laptop GPU with 16 GB RAM (e.g. RTX A2000 Laptop).
# Put changes for your machine in config.local.sh (not committed); it is loaded last and overrides these.
export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the repo folder

# Large files (model weights ~7 GB, results, images) go in data/ inside the repo (ignored by git).
export WORK=${P23_WORK:-$PROJ/data}
export HF_HOME=$WORK/hf_cache                  # Hugging Face cache (SDXL weights)
export GENEVAL_DIR=$WORK/geneval               # GenEval repo clone (optional quality scores)
export DET_DIR=$WORK/geneval_detector          # GenEval Mask2Former weights
export RESULTS=$WORK/results

# Conda envs, and the PyTorch build (cu126 needs an NVIDIA driver >= 535; check with nvidia-smi)
export ENV_MAIN=p23                            # generation / benchmarking (Python 3.11)
export ENV_GENEVAL=geneval                     # GenEval scoring (Python 3.9, mmdet 2.x)
export TORCH_VERSION=2.8.0 TORCHVISION_VERSION=0.23.0 TORCH_CUDA=cu126

# Experiment settings
export P23_DTYPE=bf16                          # one precision for every run: bf16 on RTX 30xx / A-series and newer, fp16 on older GPUs
export SDXL_RES="512 768 1024"                 # resolutions (1280 does not fit 4 GB)
export P23_BUDGETS="3.5 3 2.5"                 # VRAM budgets in GB, below the card's total (CUDA context + display use some)
export P23_VAE_TILING=1                        # tiled VAE decode in every run (a 1024 px decode alone needs > 4 GB)
export HEADROOM_GB=0.5                         # planner's VRAM safety reserve
export HOST_GB=10                              # pinned host-memory budget (16 GB RAM machine)
export NPROMPTS=3                              # prompts per run; more = tighter medians, longer grids
# Bigger GPU? e.g. 8 GB: P23_BUDGETS="7 6 5 4" HEADROOM_GB=0.75; 12-16 GB: also SDXL_RES="768 1024 1280"
# P23_VAE_TILING=0 HEADROOM_GB=1.0; then rerun python src/make_configs.py

if [ -f "$PROJ/config.local.sh" ]; then source "$PROJ/config.local.sh"; fi
