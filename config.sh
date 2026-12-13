# ---- Edit the marked lines for your cluster. Every job and script sources this file. ----
# PROJ = the folder this repo was cloned into (found automatically from this file's location).
export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Big files (model weights ~45 GB, results, images) go on scratch, not in the repo.
export WORK=${SCRATCH:-$HOME/scratch}/p23          # <-- change if your scratch has another name
export HF_HOME=$WORK/hf_cache                      # Hugging Face cache (models, datasets)
export GENEVAL_DIR=$WORK/geneval                   # GenEval repo clone
export DET_DIR=$WORK/geneval_detector              # GenEval Mask2Former weights
export RESULTS=$WORK/results

# Conda env names
export ENV_MAIN=p23                                # generation / benchmarking (Python 3.11)
export ENV_GENEVAL=geneval                         # GenEval scoring (Python 3.9, mmdet 2.x)

# PyTorch build. cu126 needs an NVIDIA driver >= 535 (check `nvidia-smi`).
# Use cu128 for Blackwell (RTX 50xx / B100 / B200) GPUs.
export TORCH_VERSION=2.8.0 TORCHVISION_VERSION=0.23.0 TORCH_CUDA=cu126

# SLURM: sbatch reads these variables, so you never have to edit the .sbatch files.
export SBATCH_PARTITION=prod                       # Almesbar default queue; check GPU partitions with: sinfo -o "%P %G %D"
SLURM_ACCOUNT_NAME=""                              # <-- your HPC project code (--account), e.g. hpc_project_code
[ -n "$SLURM_ACCOUNT_NAME" ] && export SBATCH_ACCOUNT=$SLURM_ACCOUNT_NAME
# Optional: pin a GPU type, e.g. export SBATCH_GRES=gpu:a100:1  (otherwise any 1 GPU)

# Module names differ per cluster: edit if `module avail` shows other names.
export CONDA_MODULES="miniconda/3 anaconda3 miniconda3 miniforge3"   # Almesbar: miniconda/3
export CUDA_MODULE=""                              # optional, e.g. cuda/12.6 (the pip torch ships its own CUDA)

# Models to run: download, preflight, inventory, smoke test and config grids all follow this list.
# FLUX needs ~33 GB more disk; use MODELS="sdxl" until there is room, then set it back to "sdxl flux".
export MODELS=${MODELS:-"sdxl flux"}
# One precision for every run (project rule). V100 and older GPUs have no bf16: use fp16 there.
# bf16 on A100 / H100 / L40 / RTX 30xx and newer.
export P23_DTYPE=${P23_DTYPE:-fp16}
# SDXL resolutions (inventory, configs, adaptive "mix"). Small GPUs (<= 8 GB): "512 768 1024".
export SDXL_RES=${SDXL_RES:-"768 1024 1280"}
# Small GPUs (<= 8 GB): tiled VAE decode for every run, and a smaller planner safety reserve (GB of VRAM).
export P23_VAE_TILING=${P23_VAE_TILING:-0}
export HEADROOM_GB=${HEADROOM_GB:-1.0}
export P23_BUDGETS=${P23_BUDGETS:-""}                 # VRAM budgets for make_configs.py ("" = 24 16 12 8 up to the GPU)

# Per-machine overrides (not committed): e.g. cp profiles/laptop-4gb.sh config.local.sh
if [ -f "$PROJ/config.local.sh" ]; then source "$PROJ/config.local.sh"; fi
