# Sourced by every script: makes `conda activate` work in non-interactive shells (bash script.sh).
if ! command -v conda >/dev/null 2>&1; then     # a personal install, e.g. Miniforge from setup.sh
  for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/mambaforge"; do
    [ -f "$d/etc/profile.d/conda.sh" ] && source "$d/etc/profile.d/conda.sh" && break
  done
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found: run bash setup.sh (installs Miniforge), or see https://github.com/conda-forge/miniforge" >&2
  return 1 2>/dev/null || exit 1
fi
eval "$(conda shell.bash hook)"
