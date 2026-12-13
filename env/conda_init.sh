# Sourced by every script: makes `conda activate` work in non-interactive shells (sbatch, bash script.sh).
# In jobs (_env.sh sets PURGE_MODULES=1) start from a clean module set, as the cluster docs recommend.
[ "${PURGE_MODULES:-0}" = 1 ] && module purge 2>/dev/null
if ! command -v conda >/dev/null 2>&1; then     # a personal install (local machines, e.g. Miniforge)
  for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/mambaforge"; do
    [ -f "$d/etc/profile.d/conda.sh" ] && source "$d/etc/profile.d/conda.sh" && break
  done
fi
if ! command -v conda >/dev/null 2>&1; then     # cluster module
  for m in $CONDA_MODULES; do module load "$m" 2>/dev/null && break; done
fi
[ -n "${CUDA_MODULE:-}" ] && module load "$CUDA_MODULE" 2>/dev/null
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found. Load your cluster's conda module (see CONDA_MODULES in config.sh)" >&2
  echo "       or install Miniforge: https://github.com/conda-forge/miniforge" >&2
  return 1 2>/dev/null || exit 1
fi
eval "$(conda shell.bash hook)"
