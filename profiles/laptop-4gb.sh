# Settings for one local machine with a 4 GB NVIDIA GPU and 16 GB RAM (e.g. RTX A2000 Laptop GPU, Ubuntu).
# Use:  cp profiles/laptop-4gb.sh config.local.sh     (config.sh loads config.local.sh last; it is not committed)
# Other GPUs: copy and adjust (8 GB: P23_BUDGETS="7 6 5 4", HEADROOM_GB=0.75; 12-16 GB: drop SDXL_RES, P23_VAE_TILING).
export MODELS="sdxl"                  # FLUX needs ~33 GB disk and 64 GB RAM
export P23_DTYPE=bf16                 # Ampere (RTX 30xx / A-series) and newer; fp16 on older GPUs
export SDXL_RES="512 768 1024"        # 1280 does not fit a 4 GB GPU
export P23_BUDGETS="3.5 3 2.5"        # VRAM budgets (GB); the card's 4 GB minus the CUDA context and display
export P23_VAE_TILING=1               # tiled VAE decode for every run (1024 px decode alone needs > 4 GB)
export HEADROOM_GB=0.5                # planner's VRAM safety reserve
export HOST_GB=10                     # pinned host-memory budget (16 GB RAM machine)
export NPROMPTS=3                     # prompts per run (10 on the cluster); fewer = faster grids
