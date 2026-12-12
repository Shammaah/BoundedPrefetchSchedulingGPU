# Project 23: Prefetch scheduling for diffusion under GPU memory limits — implementation plan

Source: `project.pdf` (COSC 738 Fall 2026, Project 23). Plan written 2026-12-12.

## What the project asks for (summary)

Fit a diffusion pipeline into a constrained VRAM budget by moving model blocks between CPU RAM and GPU memory,
accounting separately for text encoders, denoiser blocks and VAE (including temporary buffers). The novelty is a
**bounded prefetch planner** that picks prefetch depth from measured block execution times and PCIe transfer costs,
reserves workspace headroom, and respects a strict VRAM and pinned-host-memory budget. It must avoid both stalls and
OOMs across resolutions.

Deliverables: (1) memory inventory + offload baseline configs, (2) prefetch planner with strict VRAM and host budget,
(3) resolution and PCIe sensitivity experiments with timeline traces, (4) correctness checks + analysis of when
offload dominates.

## Sources reviewed and what each gives us

| Source | What we use from it |
|---|---|
| Diffusers **Memory Optimization guide** (`docs/source/en/optimization/memory.md`) | The three baselines: `enable_model_cpu_offload` (whole components), `enable_sequential_cpu_offload` (leaf modules, "extremely slow"), and `enable_group_offload` (`offload_type="block_level"` with `num_blocks_per_group`, or `"leaf_level"`, plus `use_stream`, `record_stream`, `low_cpu_mem_usage`, `offload_to_disk_path`). Also VAE slicing/tiling. Notes: streams need ~2x model size in CPU RAM; with `use_stream`, `num_blocks_per_group` should be 1. |
| Diffusers **Accelerate inference guide** (`optimization/fp16.md`, "Precision and compilation") | Fix one dtype (bf16/fp16) for all runs, use SDPA attention, keep `torch.compile` off for the main comparison (or on for all), and the "GPU sync" section for avoiding hidden syncs that destroy overlap. |
| **Diffusers code**, `src/diffusers/hooks/group_offloading.py` | The base we extend. `ModuleGroup` does onload/offload with pinned CPU copies (`_pin_memory`, a staging buffer, `non_blocking`, `record_stream`). `GroupOffloadingHook` prefetches only **the single next group** (`next_group`, `onload_self=False`). `LazyPrefetchGroupOffloadingHook` traces execution order on the first forward and then links groups. So today's prefetch depth is fixed at 1 with no budget awareness, which is exactly the gap the project fills. |
| **DiffusionDB** (`poloclub/diffusiondb` on Hugging Face, CC0) | Prompt source. Use `metadata.parquet` (2M subset, 1.5M unique prompts; columns include `prompt`, `width`, `height`, `step`, `cfg`, `prompt_nsfw`). Read it with pandas; the `load_dataset` script loader may fail on current `datasets`. |
| **GenEval** (`djghosh13/geneval`, paper arXiv 2310.11513) | Quality check. 553 prompts in `prompts/evaluation_metadata.jsonl`; images go in `<outdir>/<idx>/samples/000N.png` + `metadata.jsonl`; `evaluation/evaluate_images.py` (Mask2Former via mmdetection 2.x) then `summary_scores.py`. Needs its own conda env. |

## Assumptions to confirm

- "G24" is read as a 24 GB GPU class (e.g. L4, A10, RTX 4090/3090). If it is something else, only the budget numbers change.
- Model choice: **SDXL** (fits fully resident at 24 GB, so the resident baseline exists) plus one larger model that does
  not fit, e.g. **FLUX.1-dev** or **SD3.5 Large** (T5 text encoder ~9.5 GB in bf16 plus a 12B / 8B transformer). The
  larger model is where offload actually matters.

## Ordered implementation steps

### Phase 0 — Environment and hardware characterisation
1. **Pin the stack.** Fresh env with PyTorch + CUDA, a pinned Diffusers version (install from source so you can patch
   `hooks/group_offloading.py`), `accelerate`, `transformers`, `nvidia-ml-py`, `psutil`, `pandas`. Separate conda env for
   GenEval (mmdet 2.x) per its README. Record `torch.__version__`, Diffusers commit, driver, GPU and
   `nvidia-smi -q` PCIe gen/width in every result file.
2. **Measure the PCIe link.** Small benchmark: H2D and D2H copy bandwidth and latency for sizes 1 MB–1 GB, pinned vs
   pageable, on the default stream and a side stream while a matmul runs (to see contention). This gives the
   `bw(size)` curve the planner uses.
3. **Fix the measurement rules.** One dtype for all runs (bf16), SDPA attention, same scheduler, steps, guidance and seeds.
   VRAM budgets are enforced with `torch.cuda.set_per_process_memory_fraction(budget / total)`, never by changing
   precision or quantising (project rule). Host budget is enforced by the planner's pinned-byte accounting, and checked
   with RSS.

### Phase 1 — Data
4. **DiffusionDB prompt subset.** Download `metadata.parquet`, drop rows with high `prompt_nsfw`, empty or very long
   prompts (> 77 CLIP tokens), dedupe, then sample a fixed N (e.g. 200) with a fixed seed. Save as
   `prompts/diffusiondb_subset.jsonl` with its SHA256. Optionally stratify by prompt length, since T5 sequence length
   affects text-encoder workspace.
5. **GenEval prompts.** Clone the repo, use the stock `evaluation_metadata.jsonl` (553 prompts). Use the full set for
   the final quality check and a fixed ~100-prompt slice for quick checks.

### Phase 2 — Measurement harness (used by every later step)
6. **Run wrapper** `run(pipeline_cfg, offload_cfg, resolution, budget, prompts) -> record`, logging:
   - latency: total, text-encode, per denoise step, VAE decode (CUDA events);
   - GPU memory: `max_memory_allocated`, `max_memory_reserved`, NVML used (includes the CUDA context);
   - host memory: RSS (psutil), pinned bytes (from our accounting);
   - transfer bytes H2D/D2H (counted in the onload/offload hooks);
   - overlap: from a `torch.profiler` trace (or Nsight Systems): copy-stream time hidden under compute vs exposed stall time;
   - OOM as a recorded outcome, not a crash (catch `torch.OutOfMemoryError`, reset, continue).
7. **Timeline traces.** Export Chrome traces (`torch.profiler`) with NVTX ranges per block and per transfer, so each
   config has a viewable compute vs copy timeline (deliverable 3).

### Phase 3 — Memory inventory (deliverable 1)
8. **Static inventory.** Per component (each text encoder, denoiser split into its `ModuleList` blocks plus
   embed/out layers, VAE encoder/decoder): parameter and buffer bytes.
9. **Dynamic inventory.** Forward hooks per block recording peak allocated during the block minus resident weights,
   giving activation/workspace peak per block, per resolution (512, 768, 1024, 1536 where valid) and with CFG (batch x2).
   Include attention workspace and the VAE decoder, which is usually the peak at high resolution. Output one table
   per model plus a CSV for the planner.

### Phase 4 — Baselines (deliverable 1, MVP)
10. **Configs** (same seeds, dtype, steps):
    - B0 fully resident (`pipe.to("cuda")`), only where it fits;
    - B1 `enable_model_cpu_offload()`;
    - B2 `enable_sequential_cpu_offload()`;
    - B3 `enable_group_offload(offload_type="block_level", num_blocks_per_group ∈ {1,2,4})`, no stream;
    - B4 group offload, `block_level`, `num_blocks_per_group=1`, `use_stream=True` (± `record_stream`) — Diffusers' depth-1 prefetch;
    - B5 group offload, `leaf_level`, `use_stream=True` (± `low_cpu_mem_usage`).
    VAE tiling is a separate on/off factor kept identical across compared configs.
11. **Run the MVP grid**: baselines x resolutions x VRAM budgets (e.g. 24, 16, 12, 8 GB) on the DiffusionDB subset.
    Record which configs OOM where. This shows the stall-vs-OOM trade-off the planner must beat.

### Phase 5 — Cost model
12. **Per-block exec time** `t_exec(block, res, batch)`: median over steps from CUDA events, with weights resident.
13. **Per-block transfer time** `t_xfer(block) = latency + bytes / bw(bytes)` using step 2's curve, validated against
    measured onload times while compute runs concurrently.
14. **Memory per block**: weight bytes `w_b` and workspace `a_b(res)` from Phase 3. Add a safety headroom `h`
    (allocator fragmentation; take it from the gap between reserved and allocated).

### Phase 6 — Bounded prefetch planner (deliverable 2, the novelty)
15. **Formulation.** Blocks run in a known cyclic order (one cycle per denoising step; text encoders once at the start,
    VAE once at the end). Choose (a) a set R of blocks kept permanently resident and (b) a prefetch depth `d_i` at each
    position, so that at every point
    `sum(resident weights) + sum(in-flight + current block weights) + max workspace(res) + h ≤ VRAM budget`
    and `sum(pinned staging + pinned host copies) ≤ host budget`, while minimising exposed stall
    `max(0, t_xfer(i+d) − sum(t_exec of blocks i..i+d−1))`.
16. **Algorithm.** Start with greedy residency: keep blocks with the highest transfer-time-per-byte saved resident until
    the remaining budget is just enough for the streaming window. Then per position pick the smallest `d_i` that hides
    the transfer, capped by memory. Use wrap-around so the last blocks of step t prefetch the first blocks of step t+1,
    and prefetch the VAE decoder during the final steps if headroom allows. Offload text encoders fully after encoding.
17. **Adaptive part.** Re-plan when resolution or batch changes (workspace changes), and update `t_exec`/`t_xfer` with
    an EMA from the first steps so the schedule adapts to the real link.
    *Status:* 16 and 17 are implemented in `src/planner.py` (`choose_lookahead`, multi-resolution plan) and
    `src/adaptive.py` (re-plan on resolution change, EMA of CUDA-event timings). Not yet: VAE prefetch, batch changes.
18. **Implementation on top of Diffusers.** Extend `hooks/group_offloading.py`: replace the single `next_group` link
    with a bounded queue of up to `d_i` groups on a dedicated copy stream, synchronised with CUDA events (not
    `record_stream`, to keep memory release predictable). Reuse the existing pinned-copy and staging logic, but
    allocate from a fixed-size **pinned pool** whose size is charged to the host budget. Reuse the lazy tracing from
    `LazyPrefetchGroupOffloadingHook` to get block order. Expose it as `apply_planned_offloading(pipe, vram_budget, host_budget)`.
    *Status:* the memory part is implemented in our own executor (`src/common.py`, `src/ring.py`) rather than as a
    patch to Diffusers: one GPU ring of the planned window, release by CUDA events (no `record_stream`), and a pinned
    pool registered in place with `cudaHostRegister` and charged to the host budget. Not done: the Diffusers patch and
    the `apply_planned_offloading` API.

### Phase 7 — Correctness (deliverable 4)
19. **Numerical equivalence.** With the same seed, compare latents/images against B0 (or against B1 when B0 does not
    fit): expect bit-identical or max-abs-diff ≈ 0 since only placement changes. Unit tests for: device mismatch,
    blocks skipped in some steps, changes of resolution between calls, and buffer reuse races (run with
    `CUDA_LAUNCH_BLOCKING=0` and stress).
20. **Budget compliance tests.** Assert peak reserved ≤ VRAM budget and pinned bytes ≤ host budget across the whole grid; any OOM is a planner bug.
21. **GenEval.** Generate the 553 prompts x 4 images for B0/B1 and the planner, score in the GenEval env. Scores
    should match within noise, confirming offloading does not change quality.

### Phase 8 — Experiments (deliverable 3)
22. **Resolution sweep**: planner vs B1–B5 at each resolution and budget; latency, peak GPU, host RSS, pinned bytes,
    transfer bytes, overlap %.
23. **PCIe sensitivity**: pinned vs pageable; if possible two machines with different PCIe gen/width; otherwise emulate
    lower bandwidth by throttling the copy stream (chunked copies with sleep) and feeding the planner the reduced curve.
    Show how prefetch depth and residency shift as bandwidth drops.
24. **Budget sweep**: smallest VRAM budget each method survives, and latency vs budget curves.
25. **Ablations**: fixed depth 1/2/4 vs planned depth, with and without residency selection, with and without the
    workspace headroom term (expect OOM at high res without it).
    *Status:* `depth_1/2/4`, `planned_fill`, `planned_noresid`, `planned_nows` in `configs/planned.txt`.
26. **Traces**: one timeline per representative config showing stalls (B4) vs hidden transfers (planner).

### Phase 9 — Analysis and write-up (deliverable 4)
27. **When offload dominates**: compare per-step transfer bytes / bandwidth with per-step compute. Low resolution and
    few tokens (little compute per weight byte) and low budgets (little residency) are where offload time dominates
    and no prefetch depth can hide it. Plot exposed-stall fraction vs (compute per byte) to show this.
28. Report the planner's gains, its limits, and reproducibility info (versions, prompt hashes, seeds, hardware).

## Suggested order of work and milestones
- Week 1: steps 1–7 (env, PCIe benchmark, data, harness).
- Week 2: steps 8–11 (inventory + MVP baselines). This is the MVP.
- Weeks 3–4: steps 12–20 (cost model, planner, correctness).
- Week 5: steps 21–26 (GenEval + experiments).
- Week 6: steps 27–28 (analysis and write-up).

## References
- Hugging Face Diffusers, Reduce memory usage: https://huggingface.co/docs/diffusers/optimization/memory
- Hugging Face Diffusers, Precision and compilation (accelerate inference): https://huggingface.co/docs/diffusers/optimization/fp16
- Diffusers group offloading code: https://github.com/huggingface/diffusers/blob/main/src/diffusers/hooks/group_offloading.py
- DiffusionDB: https://huggingface.co/datasets/poloclub/diffusiondb
- GenEval: https://github.com/djghosh13/geneval (Ghosh, Hajishirzi, Schmidt, arXiv:2310.11513)
