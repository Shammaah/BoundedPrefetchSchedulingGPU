#!/bin/bash
# Creates the conda envs (needs internet; setup.sh calls it).   Usage: bash env/setup_env.sh [main|geneval|all]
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
  pip install ipykernel jupyterlab        # for notebooks/reproduce_report.ipynb
  command -v nsys >/dev/null || echo "NOTE: nsys not found; only run.sh profile needs it (Nsight Systems)."
fi

if [ "$WHAT" = geneval ] || [ "$WHAT" = all ]; then
  # 2) GenEval env (old mmdet 2.x / mmcv-full 1.7 stack, Python 3.9, kept separate on purpose)
  # GenEval's environment.yml pins pip packages that are no longer on PyPI (e.g. nvidia-cublas-cu11==2022.4.8),
  # so the env is built explicitly: Python 3.9, torch 1.13 + CUDA 11.7 (any recent NVIDIA GPU), the prebuilt
  # mmcv-full 1.7.2 wheel for that torch, mmdetection 2.x, open_clip and clip_benchmark (what evaluate_images.py
  # imports). A constraints file stops later installs from upgrading torch or numpy.
  [ -d "$GENEVAL_DIR/.git" ] || git clone https://github.com/djghosh13/geneval.git "$GENEVAL_DIR"
  cd "$GENEVAL_DIR"
  env_exists "$ENV_GENEVAL" || conda create -y -n "$ENV_GENEVAL" python=3.9
  conda activate "$ENV_GENEVAL"
  CONS="$GENEVAL_DIR/p23-constraints.txt"
  printf 'torch==1.13.1+cu117\ntorchvision==0.14.1+cu117\nnumpy<2\n' > "$CONS"
  pip install --upgrade "pip<24.1" "setuptools<70" wheel
  pip install -c "$CONS" torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
      --extra-index-url https://download.pytorch.org/whl/cu117
  pip install -c "$CONS" "mmcv-full==1.7.2" -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13/index.html
  pip install -c "$CONS" "open-clip-torch==2.26.1" "clip-benchmark==1.6.1" einops pandas tqdm "Pillow<11" \
      "timm<1.0" "transformers<4.40" "huggingface_hub<0.25"
  [ -d mmdetection/.git ] || git clone https://github.com/open-mmlab/mmdetection.git
  (cd mmdetection && git checkout 2.x && pip install -c "$CONS" -v -e .)
  # Mask2Former detector weights
  [ -f "$DET_DIR/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth" ] || bash ./evaluation/download_models.sh "$DET_DIR/"
  # evaluate_images.py downloads CLIP ViT-L-14 at run time; fetch it now because runs are offline
  python -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai'); print('CLIP ViT-L-14 cached')"
  python -c "import mmdet, mmcv; print('mmdet', mmdet.__version__, 'mmcv', mmcv.__version__)"
fi
echo "setup_env.sh ($WHAT) done."
