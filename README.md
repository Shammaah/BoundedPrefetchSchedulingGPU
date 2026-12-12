# Project 23 on SLURM: bounded prefetch offloading for diffusion inference

Everything needed to set up and run the experiments on a SLURM cluster: clone, run the two setup scripts on the login node, then submit the jobs in order.

Hardware target: one NVIDIA GPU with 16–24 GB VRAM and 64 GB host RAM.
- **SDXL** fits whole on that GPU, so it has a fully resident baseline.
- **FLUX.1-schnell** (~33 GB of bf16 weights, ungated, 4 steps) never fits, so it always needs offloading. It also tests the 64 GB host budget.
- Batch size is 1 everywhere, and the precision is bf16 for every run. Budgets are lowered with `torch.cuda.set_per_process_memory_fraction`, never by changing precision.

## Repo layout

| File | What it does |
|---|---|
| `config.sh` | Paths (scratch), conda env names, PyTorch CUDA build, SLURM partition/account. **Edit first.** Every script and job sources it. |
| `requirements.txt` | Pinned lock for the main env (Python 3.11). torch 2.8.0 / torchvision 0.23.0 are installed from the PyTorch CUDA index by `setup_env.sh`. |
| `env/setup_env.sh` | Creates the conda envs `p23` (main) and `geneval` (scoring), downloads the GenEval detector and pre-caches its CLIP model. Login node. |
| `env/download_assets.sh` | Downloads SDXL, FLUX.1-schnell and DiffusionDB `metadata.parquet` via `src/download_assets.py`. Login node. |
| `env/conda_init.sh` | Makes `conda activate` work inside sbatch / non-interactive shells. |
| `src/preflight.py` | Checks packages, cached models, prompt file and `logs/` before you spend GPU hours. Also runs first in the smoke job. |
| `src/common.py` | Model loading, VRAM budget, Diffusers baseline modes, the **PrefetchExecutor** (bounded prefetch on a copy stream with pinned memory) and the 3-phase runner (text encoders → denoiser → VAE, measured separately). |
| `src/jsonl.py` | File-locked JSON-lines append, so parallel array tasks can share `runs.jsonl` on NFS/Lustre. |
| `src/prepare_prompts.py` | Picks a fixed set of 200 DiffusionDB prompts and saves it with its hash. |
| `src/pcie_bench.py` | Measures the PCIe bandwidth/latency curve, pinned vs pageable, idle vs busy. |
| `src/inventory.py` | Records bytes, GPU ms and workspace for each group, and the peak and time of each phase (deliverable 1). |
| `src/planner.py` | The bounded prefetch planner (deliverable 2). Works on CPU. |
| `src/run_one.py` | Runs one experiment = model, mode, resolution, VRAM budget, and appends a JSON line. Records an OOM as a result. |
| `src/make_configs.py` | Writes the experiment grids `configs/baselines.txt` (216 runs) and `configs/planned.txt` (96 runs). `--gpu-gb 16` drops the 24 GB budget. |
| `src/compare_images.py` | Correctness check: compares same-seed images with the reference run. |
| `src/gen_geneval.py` | Generates GenEval images in its folder layout, split into shards that can resume. |
| `src/collect.py` | Turns the results into CSV tables, latency vs budget plots, and an OOM grid. |
| `slurm/*.sbatch` | The jobs below. Partition/account come from `config.sh` (`SBATCH_PARTITION`, `SBATCH_ACCOUNT`), so the files need no edits. |
| `docs/prefetch-offload-plan.md` | The project plan these scripts implement. |

## Run order

Always submit jobs **from the repo root** (the folder with `config.sh`). `logs/` is in the repo, so SLURM can write job output.

```bash
# ---------- A. once, on the LOGIN node (needs internet) ----------
git clone https://github.com/Shammaah/HPC.git ~/HPC && cd ~/HPC
nano config.sh                       # set WORK (scratch), SBATCH_PARTITION, SLURM_ACCOUNT_NAME, TORCH_CUDA
source config.sh
bash env/setup_env.sh                # both envs, ~20-40 min (or: bash env/setup_env.sh main  /  geneval)
bash env/download_assets.sh          # ~45 GB of weights into $HF_HOME
conda activate p23                   # if "conda activate" fails here: source env/conda_init.sh first
python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet
python src/make_configs.py           # 16 GB GPU: python src/make_configs.py --gpu-gb 16
python src/preflight.py              # must print "preflight passed"

# ---------- B. GPU jobs, submitted from ~/HPC (source config.sh first in every new shell) ----------
source config.sh
sbatch slurm/00_smoke.sbatch         # 1. check everything works (read logs/p23-smoke-*.out before going on)
sbatch slurm/01_pcie.sbatch          # 2. PCIe curve -> $RESULTS/pcie.json
sbatch slurm/02_inventory.sbatch     # 3. memory inventory, 6 array tasks -> $RESULTS/inventory/

# 4. baselines grid (MVP). %4 = at most 4 jobs at once. The array size follows the config file.
N=$(wc -l < configs/baselines.txt); sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/03_grid.sbatch
# 5. planner + fixed-depth ablations (needs steps 2 and 3 done; plans are made inside the job)
N=$(wc -l < configs/planned.txt);   sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/planned.txt   slurm/03_grid.sbatch

# 6. timeline traces for a few chosen configs (nsys; needs step 5 for "planned")
sbatch --export=ALL,CFG="flux group_block_stream 1024 16" slurm/04_profile.sbatch
sbatch --export=ALL,CFG="flux planned 1024 16"            slurm/04_profile.sbatch

# 7. correctness: same-seed images vs the reference run (on the login node, CPU only)
python src/compare_images.py $RESULTS/images/sdxl_resident_1024_24 $RESULTS/images/sdxl_planned_1024_12

# 8. GenEval quality: generate, then score (run eval after all 10 gen shards finish)
sbatch --export=ALL,CFG="sdxl resident 1024 0"  slurm/05_geneval_gen.sbatch
sbatch --export=ALL,CFG="sdxl planned 1024 12"  slurm/05_geneval_gen.sbatch
sbatch --export=ALL,RUN=sdxl_resident_1024_0    slurm/06_geneval_eval.sbatch
sbatch --export=ALL,RUN=sdxl_planned_1024_12    slurm/06_geneval_eval.sbatch

# 9. tables and plots
python src/collect.py $RESULTS/runs.jsonl --outdir $RESULTS/report
```

You can chain jobs so they start automatically:
`J=$(sbatch --parsable slurm/02_inventory.sbatch); sbatch --dependency=afterok:$J --array=0-95%4 --export=ALL,CONFIG=configs/planned.txt slurm/03_grid.sbatch`

If your compute nodes **do** have internet, nothing changes: jobs still run offline from the cache filled in step A, which keeps runs reproducible.

### If something fails

| Symptom | Fix |
|---|---|
| `conda not found` | Set `CONDA_MODULES` in `config.sh` to your cluster's module name (`module avail conda`), or install Miniforge in `$HOME`. |
| `torch.cuda.is_available()` is False on a GPU node | Driver too old for `TORCH_CUDA`. Check `nvidia-smi`; set `TORCH_VERSION=2.6.0 TORCHVISION_VERSION=0.21.0 TORCH_CUDA=cu118` in `config.sh` and rerun `bash env/setup_env.sh main`. |
| `sbatch: error: invalid partition` / account required | Set `SBATCH_PARTITION` / `SLURM_ACCOUNT_NAME` in `config.sh` and `source config.sh` again. |
| `LocalEntryNotFoundError` in a job | Weights are not in `$HF_HOME`; rerun `bash env/download_assets.sh` on the login node with the same `config.sh`. |
| GenEval env build fails on `mmcv-full` | Follow GenEval's README (`mim install mmcv-full==1.7.1`), or build an Apptainer image from its `environment.yml`. |

## About the Diffusers "Accelerate inference" guide

The guide's general advice (bf16, PyTorch SDPA attention, one fixed precision) shapes the setup here: every run is bf16 and uses Diffusers' default SDPA attention. Its speed-up techniques (`torch.compile`, fused QKV, channels-last, quantization) are **not** added as extra baselines, because they change compute time independently of offloading and would blur the offload comparison. They can be added as a separate ablation later if wanted.

## What each result means for the deliverables

- **Deliverable 1** (inventory + baselines): `inventory/*.json` and the `baselines` rows of `runs.jsonl`.
- **Deliverable 2** (planner): `plans/*.json`, plus the `planned` vs `depth_K` vs `group_*` rows.
- **Deliverable 3** (resolution and PCIe sensitivity, traces):
  - The resolution sweep is already in the grid.
  - For PCIe, compare pinned vs pageable (`planner.py --host-gb 0` forces pageable copies), and plan with `--bw-scale 0.5 / 0.25`.
  - If the cluster has nodes on different PCIe generations, rerun on them with `--constraint`.
  - The timelines are the `traces/*.nsys-rep` files; open them in Nsight Systems.
- **Deliverable 4** (correctness + when offload dominates): `compare_images.py`, GenEval summaries, and inventory `step_bytes_gb / bandwidth` vs `step_compute_ms`.

## Notes and known risks

- Compute nodes are assumed offline, so jobs set `HF_HUB_OFFLINE=1` and everything is downloaded in step A.
- Use `--exclusive` (already set on the PCIe and profiling jobs) so another job sharing the PCIe switch doesn't skew timings. Add it to `03_grid` too for final numbers.
- The executor assumes each offload group's weights are used inside that group's own `forward`. The smoke test (`compare_images` on `depth_1`) catches the rare model where this is false. If a device-mismatch error appears, raise `--group-mb` so that module stays in one group.
- FLUX + pinned memory: about 34 GB is pinned. On a 64 GB node keep `--mem=64G` and the planner's `--host-gb 48`. If the job is OOM-killed on the host, lower the host budget (`--export=ALL,CONFIG=...,HOST_GB=32` on the 03_grid submit) so the planner switches to pageable copies.
- GenEval needs mmdet 2.x with an old mmcv. If `setup_env.sh` fails there, follow GenEval's README. A container (Apptainer) from their `environment.yml` is the fallback.
- Time estimates per image on a 24 GB card: SDXL resident takes a few seconds, sequential offload takes minutes. The `02:00:00` limit on the grid is set for the slow baselines with 10 prompts. Lower `--n` if jobs time out.
- Not done yet: the planner's adaptive online re-timing (an EMA of measured times). The plan is made per resolution from the inventory, which covers "re-plan when resolution changes". Add the EMA in `PrefetchExecutor` if you want the online part.
