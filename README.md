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
| `src/common.py` | Model loading, VRAM budget, Diffusers baseline modes, the **PrefetchExecutor** and the 3-phase runner (text encoders → denoiser → VAE, measured separately). The executor streams weights into one preallocated GPU ring of exactly the planned window, releases space with CUDA events instead of `record_stream`, and keeps host copies in a pinned pool registered in place with `cudaHostRegister` (exact size, charged to the host budget). |
| `src/ring.py` | Space bookkeeping for the GPU ring (no torch; unit-tested in `tests/test_ring.py`). |
| `src/jsonl.py` | File-locked JSON-lines append, so parallel array tasks can share `runs.jsonl` on NFS/Lustre. |
| `src/prepare_prompts.py` | Picks a fixed set of 200 DiffusionDB prompts and saves it with its hash. |
| `src/pcie_bench.py` | Measures the PCIe bandwidth/latency curve, pinned vs pageable, idle vs busy. |
| `src/inventory.py` | Records bytes, GPU ms and workspace for each group, and the peak and time of each phase (deliverable 1). |
| `src/planner.py` | The bounded prefetch planner (deliverable 2). Works on CPU. Chooses the resident set, then the smallest prefetch depth per position that hides each transfer (from measured block ms and PCIe cost). Several inventories give one multi-resolution plan. |
| `src/adaptive.py` | Runtime adaptation for `adaptive` mode: re-plans when the resolution changes (keeps the resident set unless moving weights pays off), and corrects block and transfer times with an EMA of CUDA-event timings to re-choose the depths. |
| `src/run_one.py` | Runs one experiment = model, mode, resolution, VRAM budget, and appends a JSON line. Records an OOM as a result. |
| `src/make_configs.py` | Writes the experiment grids `configs/baselines.txt` (216 runs) and `configs/planned.txt` (200 runs) and `configs/pcie.txt` (96 runs). `--gpu-gb 16` drops the 24 GB budget. |
| `run_local.sh` | Runs the job scripts on one local GPU machine without SLURM, one after another, resuming interrupted grids. Stages: `check`, `all`, `report`, `status`, `geneval`, `profile`. |
| `env/setup_local.sh` | One-time setup on a local Ubuntu GPU machine: picks a profile, installs Miniforge if needed, builds the env, downloads SDXL, prepares prompts and configs, then runs the tests and preflight. |
| `profiles/laptop-4gb.sh` | Settings for a 4 GB GPU with 16 GB RAM (SDXL only, budgets 3.5/3/2.5 GB, tiled VAE). Copied to `config.local.sh`, which `config.sh` loads last. |
| `configs/check.txt` | Four short runs (planner, adaptive across resolutions, emulated slow link, pageable copies) used to check the new code paths before the big grids (run order step 4). |
| `src/compare_images.py` | Correctness check: compares same-seed images with the reference run. |
| `src/gen_geneval.py` | Generates GenEval images in its folder layout, split into shards that can resume. |
| `src/overlap.py` | Reads an nsys trace (measured prompts only) and computes H2D bytes, copy/compute overlap % and exposed transfer time per image. Run by `04_profile.sbatch`. |
| `src/check_correctness.py` | Compares every run's images with the reference for its model and resolution (resident, else model offload) and writes `correctness.csv`. |
| `tests/` | CPU unit tests: VRAM budget arithmetic, infeasible budgets, pageable fallback, ablations, lookahead, multi-resolution fit, adapter, overlap math, and the GPU ring (no overlap with live weights, reused space always waited on). |
| `src/collect.py` | Turns the results into CSV tables, latency vs budget plots, an OOM grid, and `transfer_memory_overlap.csv` (H2D bytes, pinned memory vs host budget, overlap). |
| `slurm/*.sbatch` | The jobs below, written to the Almesbar HPC SLURM guide: `#!/bin/bash`, `--partition=prod`, `--nodes=1 --ntasks=1`, `--gres=gpu:1`, `--mem=64G`, separate `.out`/`.err` files with `%j` or `%A_%a`, `module purge` then `module load miniconda/3`. Your `--account` and any partition change come from `config.sh` (`SBATCH_ACCOUNT`, `SBATCH_PARTITION` override the `#SBATCH` lines), so the files need no edits. |
| `docs/prefetch-offload-plan.md` | The project plan these scripts implement. |

## Run order

Submit every job **from the repo root** (the folder with `config.sh`), after `source config.sh` in each new shell.
`logs/` is in the repo, so SLURM can write job output. Results go to `$RESULTS` on scratch (set in `config.sh`).

### A. Once, on the login node (needs internet)

```bash
git clone https://github.com/Shammaah/HPC.git ~/HPC && cd ~/HPC
nano config.sh                       # set WORK (scratch), SBATCH_PARTITION, SLURM_ACCOUNT_NAME, TORCH_CUDA,
                                     # MODELS ("sdxl" if disk is short; FLUX needs ~33 GB more) and P23_DTYPE
                                     # (fp16 on V100, which has no bf16; bf16 on A100/H100 and newer)
source config.sh
bash env/setup_env.sh                # both envs, ~20-40 min (or: bash env/setup_env.sh main  /  geneval)
bash env/download_assets.sh          # weights for $MODELS into $HF_HOME: SDXL fp16 ~7 GB, FLUX ~33 GB (gated: accept its licence on HF + `hf auth login` first)
conda activate p23                   # if "conda activate" fails here: source env/conda_init.sh first
python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet
python src/make_configs.py           # 16 GB GPU: python src/make_configs.py --gpu-gb 16
python -m unittest discover -s tests # planner / adapter / overlap unit tests, CPU only, ~10 s
python src/preflight.py              # must print "preflight passed"
```

### B. Check the stack (GPU, ~1 h in total)

```bash
source config.sh
sbatch slurm/00_smoke.sbatch         # 1. resident vs our executor (depth_1) on 2 prompts, images must match
#    read logs/p23-smoke-<JOBID>.out/.err before going on
sbatch slurm/01_pcie.sbatch          # 2. PCIe curve -> $RESULTS/pcie.json                       (both can run
sbatch slurm/02_inventory.sbatch     # 3. memory inventory, 6 array tasks -> $RESULTS/inventory/  at the same time)

# 4. after 2 and 3 finish: one run of each new path (planner, adaptive across resolutions, emulated slow link,
#    pageable copies) on 2 prompts, written to separate files so the real results stay clean
sbatch --array=0-3 --export=ALL,CONFIG=configs/check.txt,RUNS=$RESULTS/check.jsonl,IMG_DIR=$RESULTS/check_images,NPROMPTS=2 slurm/03_grid.sbatch
grep -o '"mode": "[^"]*"\|"status": "[^"]*"\|"error": "[^"]*"' $RESULTS/check.jsonl   # all 4 must be "ok"
```

### C. Experiments (GPU). `%4` = at most 4 array tasks at once; array sizes follow the config files.

```bash
source config.sh
# 5. baselines (MVP): resident, model / sequential offload, Diffusers group offload. Needs nothing from B.
N=$(wc -l < configs/baselines.txt); sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/03_grid.sbatch
# 6. planner: planned, adaptive (per resolution + "mix"), and ablations: planned_fill (fill the window),
#    planned_noresid (no residency selection), planned_nows (no workspace/headroom term), depth_K. Needs 2 and 3.
N=$(wc -l < configs/planned.txt);   sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/planned.txt   slurm/03_grid.sbatch
# 7. PCIe sensitivity: links emulated at 0.5x / 0.25x, plus pageable copies. Needs 2 and 3.
N=$(wc -l < configs/pcie.txt);      sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/pcie.txt      slurm/03_grid.sbatch

# 8. timeline traces + copy/compute overlap -> $RESULTS/traces, $RESULTS/overlap.jsonl. Planned modes need 6
#    (and 7 for configs with a link field) first, because they reuse its plans. A few chosen configs:
sbatch --export=ALL,CFG="flux group_block_stream 1024 16" slurm/04_profile.sbatch
sbatch --export=ALL,CFG="flux planned 1024 16"            slurm/04_profile.sbatch
#    or overlap for every run of a grid (one exclusive node per line; baselines 216, planned 200, pcie 96 jobs):
N=$(wc -l < configs/baselines.txt); sbatch --array=0-$((N-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/04_profile.sbatch

# 9. GenEval quality: generate (10 shards each), then score after all shards finish. "planned" needs 6.
sbatch --export=ALL,CFG="sdxl resident 1024 0"  slurm/05_geneval_gen.sbatch
sbatch --export=ALL,CFG="sdxl planned 1024 12"  slurm/05_geneval_gen.sbatch
sbatch --export=ALL,RUN=sdxl_resident_1024_0    slurm/06_geneval_eval.sbatch
sbatch --export=ALL,RUN=sdxl_planned_1024_12    slurm/06_geneval_eval.sbatch
```

To submit C in one go after B, let SLURM hold each job until what it needs is done:

```bash
source config.sh
J5=$(sbatch --parsable --array=0-$(($(wc -l < configs/baselines.txt)-1))%4 --export=ALL,CONFIG=configs/baselines.txt slurm/03_grid.sbatch)
J6=$(sbatch --parsable --array=0-$(($(wc -l < configs/planned.txt)-1))%4   --export=ALL,CONFIG=configs/planned.txt   slurm/03_grid.sbatch)
J7=$(sbatch --parsable --array=0-$(($(wc -l < configs/pcie.txt)-1))%4      --export=ALL,CONFIG=configs/pcie.txt      slurm/03_grid.sbatch)
sbatch --dependency=afterany:$J6 --export=ALL,CFG="flux planned 1024 16" slurm/04_profile.sbatch
G1=$(sbatch --parsable --export=ALL,CFG="sdxl resident 1024 0" slurm/05_geneval_gen.sbatch)
G2=$(sbatch --parsable --dependency=afterany:$J6 --export=ALL,CFG="sdxl planned 1024 12" slurm/05_geneval_gen.sbatch)
sbatch --dependency=afterok:$G1 --export=ALL,RUN=sdxl_resident_1024_0 slurm/06_geneval_eval.sbatch
sbatch --dependency=afterok:$G2 --export=ALL,RUN=sdxl_planned_1024_12 slurm/06_geneval_eval.sbatch
```

`afterany` (not `afterok`) on the grids: a run that ends in OOM or "infeasible" is a recorded result, but one
failed array task would otherwise block everything after it.

### D. Analysis (login node, CPU only, after C)

```bash
conda activate p23 && source config.sh
python src/check_correctness.py $RESULTS/images --out $RESULTS/correctness.csv   # every run vs its reference
python src/collect.py $RESULTS/runs.jsonl --outdir $RESULTS/report
cat $RESULTS/report/summary.md       # budget compliance, prediction error, when offload dominates, correctness
#    one pair by hand: python src/compare_images.py $RESULTS/images/sdxl_resident_1024_24 $RESULTS/images/sdxl_planned_1024_12
```

Re-running a config appends a second line to `runs.jsonl`; tables keep both (pivot tables average them).
Delete or move `runs.jsonl` before a clean full rerun.

## Running on a single local GPU (no SLURM)

Tested target: Ubuntu laptop with an **NVIDIA RTX A2000 Laptop GPU (4 GB)**, 16 GB RAM, driver 580 / CUDA 13.
Any Linux machine with one NVIDIA GPU works the same way. You need about 25 GB of free disk.
It runs SDXL only, because FLUX needs about 33 GB of disk and 64 GB of RAM.
`run_local.sh` runs the cluster job scripts one after another and resumes an interrupted grid.

The machine's settings live in `config.local.sh`, which `config.sh` loads last and git does not track.
For a 4 GB GPU, `env/setup_local.sh` copies it from `profiles/laptop-4gb.sh`:

- SDXL only, bf16
- resolutions 512 / 768 / 1024
- VRAM budgets 3.5 / 3 / 2.5 GB
- tiled VAE decode
- 0.5 GB headroom
- 10 GB pinned-host budget
- 3 prompts per run

On a bigger GPU, edit `P23_BUDGETS` and `SDXL_RES` in `config.local.sh`, then rerun `python src/make_configs.py`.

```bash
# 1. once (~30-40 min: Miniforge if missing, conda env, SDXL fp16 ~7 GB, prompts, configs, tests, preflight)
git clone https://github.com/Shammaah/HPC.git ~/HPC && cd ~/HPC      # or: cd ~/HPC && git pull
bash env/setup_local.sh                     # WITH_GENEVAL=1 bash env/setup_local.sh  to also build the GenEval env

# 2. run (inside tmux, so closing the terminal does not stop it; Ctrl+B then D detaches, tmux attach -t p23 returns)
tmux new -s p23
bash run_local.sh check                     # smoke, PCIe curve, inventory, 4 check runs (~20-40 min); all lines "ok"
bash run_local.sh all                       # ~196 runs (several hours); rerun the same command to resume
bash run_local.sh status                    # progress, from any terminal

# 3. results
bash run_local.sh report                    # -> $RESULTS/report/summary.md, CSVs and plots ($RESULTS = ~/scratch/p23/results)
bash run_local.sh geneval                   # optional: GenEval on 50 prompts, reference vs planner (needs WITH_GENEVAL=1)
bash run_local.sh profile "sdxl planned 1024 3"   # optional: nsys timeline + overlap (needs Nsight Systems)
```

What to expect on 4 GB:

- **Most baselines fail on purpose.** `resident` and `model` offload cannot fit SDXL in 4 GB, so they are recorded as `oom`. That is a result: it shows where offload is required.
- **The correctness reference.** It is `sequential` offload, used automatically when resident does not fit.
- **Host RAM.** `group_leaf_stream` (non-lowcpu) may be killed by the 16 GB RAM limit. It is then recorded as an error, and the grid continues.
- **Before reporting, check the memory-path counters.** `ring_overflow` and `pin_fallback` should be 0. They are under `phases_median` in `runs.jsonl`: `grep -o '"ring_overflow": [0-9.]*' $RESULTS/runs.jsonl | sort | uniq -c`.
- **Logs.** They are in `logs/local-*.log`. Every result records this machine's GPU, driver and PCIe link.

## Monitoring and controlling jobs (Almesbar HPC)

```bash
squeue --user=$USER                         # your queued/running jobs (arrays show as JOBID_TASK)
scontrol show job <JOBID>                   # details of one job, e.g. 4324_4 for an array task
sacct -j <JOBID> --format=jobid,jobname,start,elapsed,state,maxrss,nodelist   # finished jobs, incl. peak host RAM
tail -f logs/p23-smoke-<JOBID>.out          # follow output live (errors go to the matching .err file)
scancel <JOBID>                             # kill a job or a whole array
scancel <JOBID>_[4-5]                       # kill some array tasks
sinfo -o "%P %G %D %t"                      # partitions, GPUs (GRES) and node states
```

Notes for this cluster:
- **Memory:** a GPU node gives only 11 GB of host RAM by default, so every job asks for `--mem=64G` explicitly. FLUX needs it (about 34 GB of pinned weights).
- **Account:** jobs need your HPC project code. Set `SLURM_ACCOUNT_NAME` in `config.sh`; `source config.sh` exports it as `SBATCH_ACCOUNT`, which sbatch applies to every job.
- **Partition:** the scripts use `prod` (the default queue). If GPUs live in a different partition (check `sinfo -o "%P %G"`), set `SBATCH_PARTITION` in `config.sh`.
- **Interactive debugging** on a GPU node: `srun --partition=devel --nodes=1 --ntasks=1 --gres=gpu:1 --mem=64G --time=1:00:00 --account=<code> --pty /bin/bash`, then `cd ~/HPC && source config.sh && source env/conda_init.sh && conda activate p23`. Use `--partition=prod` if `devel` has no GPUs.
- Email alerts: add `--mail-type=END,FAIL --mail-user=<you>` to any `sbatch` command.

If your compute nodes **do** have internet, nothing changes: jobs still run offline from the cache filled in step A, which keeps runs reproducible.

### If something fails

| Symptom | Fix |
|---|---|
| `conda not found` | Set `CONDA_MODULES` in `config.sh` to your cluster's module name (`module avail conda`), or install Miniforge in `$HOME`. |
| `torch.cuda.is_available()` is False on a GPU node | Driver too old for `TORCH_CUDA`. Check `nvidia-smi`; set `TORCH_VERSION=2.6.0 TORCHVISION_VERSION=0.21.0 TORCH_CUDA=cu118` in `config.sh` and rerun `bash env/setup_env.sh main`. |
| `sbatch: error: invalid partition` / account required | Set `SBATCH_PARTITION` / `SLURM_ACCOUNT_NAME` in `config.sh` and `source config.sh` again. |
| `LocalEntryNotFoundError` in a job | Weights are not in `$HF_HOME`; rerun `bash env/download_assets.sh` on the login node with the same `config.sh`. |
| `No matching distribution found for nvidia-cublas-cu11==2022.4.8` | GenEval's own `environment.yml` no longer installs; `setup_env.sh` now builds the env without it. Remove the half-built env and rerun: `conda env remove -n geneval -y && bash env/setup_env.sh geneval`. |
| GenEval env build fails on `mmcv-full` (it tries to compile) | The prebuilt wheel is for Python 3.9 + torch 1.13.1 + cu117; check those versions in the `geneval` env. Fallback: `pip install -U openmim && mim install mmcv-full==1.7.2`. |

## About the Diffusers "Accelerate inference" guide

The guide's general advice (bf16, PyTorch SDPA attention, one fixed precision) shapes the setup here: every run is bf16 and uses Diffusers' default SDPA attention. Its speed-up techniques (`torch.compile`, fused QKV, channels-last, quantization) are **not** added as extra baselines, because they change compute time independently of offloading and would blur the offload comparison. They can be added as a separate ablation later if wanted.

## What each result means for the deliverables

- **Deliverable 1** (inventory + baselines): `inventory/*.json` and the `baselines` rows of `runs.jsonl`.
- **Deliverable 2** (planner): `plans/*.json`, plus the `planned` vs `planned_fill` / `planned_noresid` / `planned_nows` (ablations) vs `adaptive` vs `depth_K` vs `group_*` rows. `report/min_budget.csv` gives the smallest budget each method survives; `report/plans_vs_link.csv/.png` show how residency and prefetch depth shift as the link slows. `adaptive mix` rows record `latency_s_median_by_res` and the re-plan counters (`phases_last.adapt_*`).
- **Deliverable 3** (resolution and PCIe sensitivity, traces):
  - The resolution sweep is already in the grid.
  - PCIe: `configs/pcie.txt` (step 5b) runs our executor modes on links emulated at 0.5x and 0.25x of the measured one (`run_one.py --link`; the copy stream busy-waits so each copy takes bytes / slower bandwidth) and with pageable copies. `planned` is re-planned for the slower link; `adaptive` starts from the nominal plan and must learn it online. Results: `report/pcie_latency.csv`, `report/pcie_<model>.png`. Diffusers baselines cannot be slowed this way; for a real second link, rerun on nodes of another PCIe generation with `--constraint`.
  - The timelines are the `traces/*.nsys-rep` files; open them in Nsight Systems. Overlap numbers: `overlap.jsonl`, merged into `report/transfer_memory_overlap.csv`.
- **Deliverable 4** (correctness + when offload dominates):
  - `correctness.csv` (every run vs its resident / model-offload reference), the unit tests in `tests/`, GenEval summaries.
  - `report/budget_compliance.csv`: peak reserved GPU memory vs VRAM budget, pinned memory vs host budget, any OOM in `planned`, `planned_fill` or `adaptive` (a planner bug; `planned_nows` is expected to OOM at high resolution).
  - `report/prediction.csv`: planner-predicted vs measured step time.
  - `report/offload_dominance.csv/.png`: R = transfer time (H2D bytes / link) / denoiser compute time, against the slowdown vs resident. R >= 1 is transfer-bound (offload dominates, no schedule can hide it); R < 1 with a large slowdown is schedule-bound (hideable but not hidden). `summary.md` lists where each model becomes transfer-bound.

## Notes and known risks

- Every result records versions, driver, CUDA, PCIe gen/width, host, the prompt file's SHA256 and the seeds. `prepare_prompts.py` also writes `configs/diffusiondb_subset.jsonl.sha256` (`sha256sum -c` checks it).
- Our executor's pinned memory is registered with `cudaHostRegister`, so it does not appear in PyTorch's `pinned_alloc_*` stats; use `pinned_gb` (our exact accounting). If registration is unavailable it falls back to `pin_memory()` and counts `pin_fallback`.
- Compute nodes are assumed offline, so jobs set `HF_HUB_OFFLINE=1` and everything is downloaded in step A.
- Use `--exclusive` (already set on the PCIe and profiling jobs) so another job sharing the PCIe switch doesn't skew timings. Add it to `03_grid` too for final numbers.
- The executor assumes each offload group's weights are used inside that group's own `forward`. The smoke test (`compare_images` on `depth_1`) catches the rare model where this is false. If a device-mismatch error appears, raise `--group-mb` so that module stays in one group.
- FLUX + pinned memory: about 34 GB is pinned. On a 64 GB node keep `--mem=64G` and the planner's `--host-gb 48`. If the job is OOM-killed on the host, lower the host budget (`--export=ALL,CONFIG=...,HOST_GB=32` on the 03_grid submit) so the planner switches to pageable copies.
- GenEval needs mmdet 2.x with an old mmcv. `setup_env.sh` installs a fixed set (Python 3.9, torch 1.13.1+cu117, prebuilt mmcv-full 1.7.2, mmdet 2.x) instead of GenEval's `environment.yml`, which pins packages no longer on PyPI.
- Time estimates per image on a 24 GB card: SDXL resident takes a few seconds, sequential offload takes minutes. The `02:00:00` limit on the grid is set for the slow baselines with 10 prompts. Lower `--n` if jobs time out.
- The planner budgets the denoiser phase. The text-encoder window (2 GB) and the VAE (moved whole) are measured per phase but not planned; at the highest resolutions and smallest budgets, VAE decode can be what runs out of memory.
