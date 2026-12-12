# Sourced by every job: find the repo, load config + conda, go offline, cd into the repo.
# sbatch copies the script to a spool dir, so locate the repo from the submit directory.
_ROOT=${SLURM_SUBMIT_DIR:-$PWD}
if [ ! -f "$_ROOT/config.sh" ]; then
  echo "ERROR: submit jobs from the repo root (the folder with config.sh), e.g. cd ~/HPC && sbatch slurm/00_smoke.sbatch" >&2
  exit 1
fi
source "$_ROOT/config.sh"
export PURGE_MODULES=1
source "$PROJ/env/conda_init.sh" || exit 1
if [ "${USE_ENV:-main}" = geneval ]; then conda activate "$ENV_GENEVAL" || exit 1; else conda activate "$ENV_MAIN" || exit 1; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$PROJ"
mkdir -p logs "$RESULTS"/{inventory,plans,images,traces,geneval}
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | env $CONDA_DEFAULT_ENV | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv
