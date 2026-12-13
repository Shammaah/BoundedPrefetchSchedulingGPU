"""Checks that a job will find everything it needs, BEFORE you spend GPU hours.
Run on the login node after setup (python src/preflight.py), and it runs at the start of the smoke job.
Exits non-zero and lists every problem it finds."""
import importlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problems, notes = [], []


def need_env(*names):
    for n in names:
        if not os.environ.get(n):
            problems.append(f"${n} is not set: run `source config.sh` first")


need_env("WORK", "HF_HOME", "RESULTS")
for mod in ("torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "sentencepiece",
            "google.protobuf", "pandas", "pyarrow", "psutil", "matplotlib", "numpy", "PIL"):
    try:
        m = importlib.import_module(mod)
        if mod in ("torch", "diffusers", "transformers"):
            notes.append(f"{mod} {m.__version__}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"cannot import {mod}: {e!r} (run bash env/setup_env.sh main)")

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        notes.append(f"GPU {p.name} {p.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}")
        if p.total_memory / 2**30 < 23:
            notes.append("GPU < 24 GB: budget 24 rows behave like 'no cap'; run "
                         "`python src/make_configs.py --gpu-gb 16` to drop them")
    else:
        notes.append("no GPU visible (fine on the login node)")
except Exception:
    pass

# models must be in the local cache (compute nodes are offline). Ask Diffusers for exactly the files a run loads
# (same lookup as DiffusionPipeline.from_pretrained, incl. the fp16 variant), so a deliberately partial download
# (SDXL fp16 files only) passes, and a missing file a run needs fails.
repos = {"sdxl": ("stabilityai/stable-diffusion-xl-base-1.0", {"variant": "fp16"}),
         "flux": ("black-forest-labs/FLUX.1-schnell", {})}
models = os.environ.get("MODELS", "sdxl flux").split()
notes.append(f"models: {' '.join(models)} | precision: {os.environ.get('P23_DTYPE', 'bf16')}")
try:
    from diffusers import DiffusionPipeline
    for m in models:
        if m not in repos:
            problems.append(f"unknown model {m!r} in MODELS (known: {', '.join(repos)})")
            continue
        repo, kw = repos[m]
        try:
            path = DiffusionPipeline.download(repo, local_files_only=True, **kw)
            if not os.path.exists(os.path.join(path, "model_index.json")):
                raise FileNotFoundError("model_index.json")
            notes.append(f"cached: {repo}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{repo} not usable from the $HF_HOME cache ({type(e).__name__}: {str(e)[:200]}): "
                            "run bash env/download_assets.sh")
except ImportError:
    pass

for rel, fix in (("configs/diffusiondb_subset.jsonl",
                  "python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet"),
                 ("configs/baselines.txt", "python src/make_configs.py"),
                 ("configs/planned.txt", "python src/make_configs.py"),
                 ("configs/pcie.txt", "python src/make_configs.py")):
    if not os.path.exists(os.path.join(ROOT, rel)):
        problems.append(f"missing {rel}: run {fix}")
if not os.path.isdir(os.path.join(ROOT, "logs")):
    problems.append("missing logs/ (SLURM cannot write job output): mkdir -p logs")

print("\n".join("  ok   " + n for n in notes))
if problems:
    print("\n".join("  FAIL " + p for p in problems))
    sys.exit(1)
print("preflight passed")
