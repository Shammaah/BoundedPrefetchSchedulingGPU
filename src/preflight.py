"""Checks that the runs will find everything they need, BEFORE you spend GPU hours.
Run by setup.sh and at the start of the smoke test (python src/preflight.py).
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
        budgets = [float(x) for x in os.environ.get("P23_BUDGETS", "0").split()]
        if max(budgets) > p.total_memory / 2**30:
            problems.append(f"P23_BUDGETS ({os.environ.get('P23_BUDGETS')}) exceeds this GPU's "
                            f"{p.total_memory / 2**30:.1f} GB: lower it in config.sh, then python src/make_configs.py")
    else:
        problems.append("no CUDA GPU visible to PyTorch: check nvidia-smi and TORCH_CUDA in config.sh")
except Exception:
    pass

# SDXL must be in the local cache (runs are offline). Ask Diffusers for exactly the files a run loads
# (same lookup as DiffusionPipeline.from_pretrained, incl. the fp16 variant), so the deliberately partial download
# (fp16 files only) passes, and a missing file a run needs fails.
notes.append(f"precision: {os.environ.get('P23_DTYPE', 'bf16')} | budgets: {os.environ.get('P23_BUDGETS')} GB "
             f"| resolutions: {os.environ.get('SDXL_RES')}")
try:
    from diffusers import DiffusionPipeline
    for repo, kw in [("stabilityai/stable-diffusion-xl-base-1.0", {"variant": "fp16"})]:
        try:
            path = DiffusionPipeline.download(repo, local_files_only=True, **kw)
            if not os.path.exists(os.path.join(path, "model_index.json")):
                raise FileNotFoundError("model_index.json")
            notes.append(f"cached: {repo}")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{repo} not usable from the $HF_HOME cache ({type(e).__name__}: {str(e)[:200]}): "
                            "run python src/download_assets.py (or bash setup.sh)")
except ImportError:
    pass

for rel, fix in (("configs/diffusiondb_subset.jsonl",
                  "python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet"),
                 ("configs/baselines.txt", "python src/make_configs.py"),
                 ("configs/planned.txt", "python src/make_configs.py"),
                 ("configs/pcie.txt", "python src/make_configs.py")):
    if not os.path.exists(os.path.join(ROOT, rel)):
        problems.append(f"missing {rel}: run {fix}")

print("\n".join("  ok   " + n for n in notes))
if problems:
    print("\n".join("  FAIL " + p for p in problems))
    sys.exit(1)
print("preflight passed")
