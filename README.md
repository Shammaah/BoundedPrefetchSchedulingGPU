# Project 23: bounded prefetch offloading for diffusion inference

This project runs SDXL under an explicit GPU-memory (VRAM) budget, on one local NVIDIA GPU. It compares:
- fully resident execution (when it fits)
- Diffusers' offload modes (model, sequential and group offload)
- our planner, which decides which weights stay resident and how far ahead to prefetch each block, from measured block times and PCIe transfer costs

The plan is in [docs/prefetch-offload-plan.md](docs/prefetch-offload-plan.md).

**Target machine:** Ubuntu with one NVIDIA GPU, a driver of 535 or newer, about 25 GB of free disk and internet for the setup. The defaults in `config.sh` are for a **4 GB laptop GPU with 16 GB RAM** (RTX A2000 Laptop).

**Scope:**
- **Model:** SDXL only. FLUX, in the original plan, needs about 33 GB of disk and 64 GB of RAM.
- **Batch size and precision:** batch size is 1, and every run uses one precision (bf16).
- **How budgets are applied:** each VRAM budget is enforced with `torch.cuda.set_per_process_memory_fraction`, never by changing precision.

## Quick start

```bash
git clone https://github.com/Shammaah/BoundedPrefetchSchedulingGPU.git ~/BoundedPrefetchSchedulingGPU && cd ~/BoundedPrefetchSchedulingGPU
bash setup.sh                 # once, ~30-40 min: Miniforge (if no conda), env, SDXL ~7 GB, prompts, configs, tests

tmux new -s p23               # keeps running if the terminal closes (Ctrl+B then D detaches; tmux attach -t p23)
bash run.sh check             # ~20-40 min: smoke test, PCIe curve, inventory, 4 check runs; every line must say "ok"
bash run.sh all               # ~196 runs + 2 traces, several hours; rerun the same command to resume after a stop
bash run.sh status            # progress, from any terminal

bash run.sh report            # tables + summary -> data/results/report/summary.md
jupyter lab notebooks/reproduce_report.ipynb    # all report figures and tables (conda activate p23 first)
```

**Timeline traces (deliverable 3) need Nsight Systems.** Install it before `run.sh all`. You can get the Linux `.deb` from https://developer.nvidia.com/nsight-systems, or run `sudo apt install nsight-systems-cli` if NVIDIA's CUDA apt repository is set up. Check it with `nsys --version`.

`run.sh all` then records two timelines at the largest resolution and second budget:
- Diffusers' stream prefetch (`group_block_stream`, depth 1)
- our `planned` schedule

Without nsys, that step is skipped with a note. Run `bash run.sh traces` later to record them.

Optional steps:

```bash
bash setup.sh --geneval && bash run.sh geneval      # GenEval quality on 50 prompts, reference vs planner
LIMIT=0 SAMPLES=4 bash run.sh geneval               # the full GenEval set (553 prompts x 4 images; ~1-2 days here)
bash run.sh profile "sdxl planned 768 3.5"          # a trace for any other config
```

**Other GPUs:** put your values in `config.local.sh`. It is not committed, and it overrides `config.sh`. Then run `python src/make_configs.py`. For example, for 8 GB:

```bash
echo 'export P23_BUDGETS="7 6 5 4" HEADROOM_GB=0.75' > config.local.sh
```

## What to expect on a 4 GB GPU

- **Some baselines fail on purpose.** `resident` and `model` offload cannot fit SDXL in 4 GB, so they are recorded as `oom`. That is a result: it shows where offloading is required.
- **The correctness reference.** It is `sequential` offload, used automatically when resident does not fit.
- **Host RAM.** `group_leaf_stream` (non-lowcpu) may be killed by the 16 GB RAM limit. It is then recorded as an error, and the grid continues.
- **Check the memory-path counters.** `ring_overflow` and `pin_fallback` should be 0. The notebook (section 6) checks them.

## Repo layout

| Path | What it does |
|---|---|
| `config.sh` | All settings: data folder, conda env names, PyTorch CUDA build, precision, resolutions, VRAM budgets, host budget, prompts per run. Every script sources it. |
| `setup.sh` | One-time setup (see Quick start). |
| `run.sh` | Runs the experiments one after another with a log per step in `logs/`. Stages: `check`, `grid`, `all`, `traces`, `report`, `status`, `geneval`, `profile`. |
| `scripts/` | One script per step, called by `run.sh`. `smoke.sh`, `pcie.sh`, `inventory.sh <res>`, `run_config.sh "<config line>"` (plans first for planner modes), `profile.sh`, `geneval_gen.sh`, `geneval_eval.sh`. `_env.sh` loads the config and conda env and works offline. |
| `env/` | `setup_env.sh` builds the conda envs: `p23` (main, from `requirements.txt`) and `geneval`. `conda_init.sh` makes `conda activate` work in scripts. |
| `requirements.txt` | Pinned packages for the main env (Python 3.11). torch / torchvision come from the PyTorch CUDA index. |
| `src/download_assets.py` | Downloads SDXL (fp16 weights) and the DiffusionDB prompt metadata. |
| `src/prepare_prompts.py` | Picks a fixed set of 200 DiffusionDB prompts (safe, unique, at most 77 CLIP tokens so SDXL never truncates them) and saves it with its SHA256. |
| `src/make_configs.py` | Writes the grids in `configs/`: `baselines.txt`, `planned.txt`, `pcie.txt`, `check.txt`. One run per line: `model mode res budget_gb [link]`. |
| `src/preflight.py` | Checks packages, GPU, cached model, prompts and grids before any GPU time is spent. |
| `src/common.py` | Model loading, VRAM budget, the Diffusers baseline modes, the **PrefetchExecutor** and the 3-phase runner (text encoders, denoiser, VAE, each measured separately). The executor works as follows: <ul><li>It streams weights into one preallocated GPU ring of exactly the planned size.</li><li>It frees ring space with CUDA events.</li><li>It keeps host copies in a pinned pool registered with `cudaHostRegister`, and charges that pool to the host budget.</li></ul> |
| `src/ring.py` | Space bookkeeping for the GPU ring (no torch, unit-tested). |
| `src/pcie_bench.py` | PCIe bandwidth/latency curve: pinned vs pageable, idle vs busy. |
| `src/inventory.py` | Bytes, GPU ms and workspace for each weight group, and the peak and time of each phase (deliverable 1). |
| `src/planner.py` | The bounded prefetch planner (deliverable 2), CPU only. It chooses the resident set, then the smallest prefetch depth per position that hides each transfer. Several inventories give one multi-resolution plan. |
| `src/adaptive.py` | The `adaptive` mode. It re-plans when the resolution changes, and corrects block and transfer times from CUDA-event timings (EMA) to re-choose depths. |
| `src/run_one.py` | Runs one experiment and appends a JSON line to `runs.jsonl`. It records OOM / infeasible as results, and records versions, driver, PCIe link, prompt hash and seeds. |
| `src/compare_images.py`, `src/check_correctness.py` | Same-seed image comparison against the reference (resident, else model offload, else sequential). `check_correctness.py` writes `correctness.csv`. |
| `src/overlap.py` | Reads an nsys trace: H2D bytes, copy/compute overlap % and exposed transfer time per image. |
| `src/gen_geneval.py` | GenEval images in GenEval's folder layout (resumable). |
| `src/collect.py` | Turns `runs.jsonl` into the report tables, plots and `summary.md`. |
| `src/jsonl.py` | File-locked JSON-lines append. |
| `notebooks/reproduce_report.ipynb` | Rebuilds every report table and figure from the results. CPU only. |
| `tests/` | CPU unit tests for the planner, adapter, overlap math and GPU ring (`python -m unittest discover -s tests`). |

Generated and large files are not committed. `data/` holds the model cache, prompt metadata and `data/results/`. `configs/` holds the grids and the prompt subset. `logs/` holds one log per step.

## The experiments (`run.sh all`)

1. **check** has four parts:
   - **Smoke test.** The reference and our executor must give the same images on 2 prompts.
   - **PCIe curve.** Written to `pcie.json`.
   - **Memory inventory.** One per resolution, written to `inventory/`.
   - **Check runs.** One short run of each new code path: planner, adaptive across resolutions, emulated slow link, pageable copies.
2. **baselines** (MVP): resident, model / sequential offload, Diffusers group offload (block and leaf, with and without streams). Every resolution × budget.
3. **planned**: `planned`, `adaptive` (per resolution, plus `mix` across resolutions in one process), fixed-depth `depth_K`, and the ablations:
   - `planned_fill` fills the window.
   - `planned_noresid` has no residency selection.
   - `planned_nows` has no workspace reserve, so it may OOM by design.
4. **pcie**: planner modes on links emulated at 0.5× and 0.25× the measured bandwidth, and with pageable copies, at the middle resolution.
5. **traces**: two nsys timelines, if Nsight Systems is installed.
6. **report**: `check_correctness.py`, then `collect.py`.

Re-running a config appends a second line to `runs.jsonl`. Tables keep both, and pivot tables average them.

## What each result means for the deliverables

- **Deliverable 1** (inventory + baselines): `inventory/*.json` and the baseline rows of `runs.jsonl`.
- **Deliverable 2** (planner with strict VRAM and host budgets):
  - **Plans and comparisons:** `plans/*.json`, plus the planner rows vs the ablations, `depth_K` and `group_*`.
  - **`report/min_budget.csv`:** the smallest budget each method survives.
  - **`report/budget_compliance.csv`:** peak reserved GPU memory vs the VRAM budget, and pinned memory vs the host budget. Any OOM in `planned` / `planned_fill` / `adaptive` is a planner bug.
  - **`report/prediction.csv`:** predicted vs measured step time.
- **Deliverable 3** (resolution and PCIe sensitivity, traces):
  - **Resolution sweep:** already in the grid.
  - **PCIe:** `report/pcie_latency.csv` and `report/plans_vs_link.csv`. The latter shows how residency and prefetch depth shift as the link slows. The slow link is emulated: the copy stream busy-waits so each copy takes bytes / slower bandwidth.
  - **Timelines:** `traces/*.nsys-rep` (open them in Nsight Systems) and `overlap.jsonl`.
- **Deliverable 4** (correctness, and when offload dominates):
  - **Correctness:** `correctness.csv`, the unit tests and the GenEval summaries.
  - **`report/offload_dominance.csv`:** R = (H2D bytes / link bandwidth) / denoiser compute time.
    - R ≥ 1 is transfer-bound: no schedule can hide the copies.
    - R < 1 with a large slowdown is schedule-bound: the copies were hideable but not hidden.

## Notes and known limits

- **Reproducibility.** Every result records the GPU, driver, CUDA, PCIe gen/width, package versions, the prompt file's SHA256 and the seeds. Runs are offline (`HF_HUB_OFFLINE=1`) from the cache `setup.sh` filled.
- **GPU memory, two views.** `peak_reserved_gb` is PyTorch's allocator, and the VRAM budget applies to it. `nvml_peak_ours_gb` is the whole device as NVML sees it, sampled every 20 ms, minus what other processes held before the run (`nvml_other_gb`). It adds the CUDA context and library workspaces, so it is higher by a few hundred MB.
- **Pinned-memory accounting.** Our pinned memory is registered with `cudaHostRegister`, so PyTorch's `pinned_alloc_*` stats do not show it. Use `pinned_gb` (our exact accounting) instead. If registration fails, the executor falls back to `pin_memory()` and counts `pin_fallback`.
- **Group boundaries.** The executor assumes each group's weights are used inside that group's own `forward`. The smoke test catches a model where this is false.
- **What the planner budgets.** It budgets the denoiser phase. The text-encoder window (2 GB) and the VAE are measured per phase but not planned. The VAE is decoded tiled on small GPUs.
- **Speed-ups not used.** `torch.compile`, fused QKV and quantization are not used. They change compute time independently of offloading and would blur the comparison.
- **Fair timings.** For final numbers, close other GPU programs: a browser or desktop compositor shares the GPU and the PCIe link.

## If something fails

| Symptom | Fix |
|---|---|
| `nvidia-smi` not found / no GPU in preflight | Install the NVIDIA driver (`sudo ubuntu-drivers install`) and reboot. |
| `torch.cuda.is_available()` is False | Driver too old for `TORCH_CUDA`. Set `TORCH_VERSION=2.6.0 TORCHVISION_VERSION=0.21.0 TORCH_CUDA=cu118` in `config.local.sh` and rerun `bash setup.sh`. |
| `conda: command not found` in a new terminal | `source ~/miniforge3/etc/profile.d/conda.sh` (or `~/miniforge3/bin/conda init bash` once, then reopen the terminal). |
| `LocalEntryNotFoundError` | The weights are not in `data/hf_cache`. Rerun `bash setup.sh`. |
| A step says FAILED | Read `logs/<step>.log`. OOM and infeasible are recorded results, not failures. |
| GenEval env fails on `mmcv-full` | The prebuilt wheel needs Python 3.9 + torch 1.13.1 + cu117 in the `geneval` env. Fallback: `pip install -U openmim && mim install mmcv-full==1.7.2`. |
