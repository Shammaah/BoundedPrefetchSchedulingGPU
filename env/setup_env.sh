#!/bin/bash
# Run ONCE on the LOGIN node (needs internet).   Usage: bash env/setup_env.sh [main|geneval|all]
# Creates the conda envs. Safe to re-run: an env that already exists is updated, not recreated.
set -eo pipefail
WHAT=${1:-all}
source "$(dirname "$0")/../config.sh"
source "$PROJ/env/conda_init.sh"

env_exists() { conda env list | awk '{print $1}' | grep -qx "$1"; }

if [ "$WHAT" = main ] || [ "$WHAT" = all ]; then
  # 1) main env: PyTorch (CUDA build) + pinned Diffusers stack from requirements.txt
  env_exists "$ENV_MAIN" || conda create -y -n "$ENV_MAIN" python=3.11
  conda activate "$ENV_MAIN"
  pip install --upgrade pip
  pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" \
      --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
  pip install -r "$PROJ/requirements.txt"
  python -c "import torch, diffusers, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| diffusers', diffusers.__version__, '| transformers', transformers.__version__)"
  command -v nsys >/dev/null || echo "NOTE: nsys not on PATH here; slurm/04_profile.sbatch tries 'module load nsight-systems'."
fi

if [ "$WHAT" = geneval ] || [ "$WHAT" = all ]; then
  # 2) GenEval env (old mmdet 2.x / mmcv-full 1.7 stack, Python 3.9, kept separate on purpose)
  [ -d "$GENEVAL_DIR/.git" ] || git clone https://github.com/djghosh13/geneval.git "$GENEVAL_DIR"
  cd "$GENEVAL_DIR"
  env_exists "$ENV_GENEVAL" || conda env create -n "$ENV_GENEVAL" -f environment.yml
  conda activate "$ENV_GENEVAL"
  [ -d mmdetection/.git ] || git clone https://github.com/open-mmlab/mmdetection.git
  (cd mmdetection && git checkout 2.x && pip install -v -e .)
  # Mask2Former detector weights
  [ -f "$DET_DIR/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth" ] || bash ./evaluation/download_models.sh "$DET_DIR/"
  # evaluate_images.py downloads CLIP ViT-L-14 at run time; fetch it now because compute nodes are offline
  python -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai'); print('CLIP ViT-L-14 cached')"
  python -c "import mmdet, mmcv; print('mmdet', mmdet.__version__, 'mmcv', mmcv.__version__)"
fi
echo "setup_env.sh ($WHAT) done."
