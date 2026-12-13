# Sourced by every stage script: load config.sh and conda, work offline from the local model cache, cd to the repo.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_ROOT/config.sh"
source "$PROJ/env/conda_init.sh" || exit 1
if [ "${USE_ENV:-main}" = geneval ]; then conda activate "$ENV_GENEVAL" || exit 1; else conda activate "$ENV_MAIN" || exit 1; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$PROJ"
mkdir -p logs "$RESULTS"/{inventory,plans,images,traces,geneval}
echo "$(hostname) | env $CONDA_DEFAULT_ENV | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
