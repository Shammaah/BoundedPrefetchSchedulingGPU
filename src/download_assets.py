"""Download the model weights and DiffusionDB prompt metadata (run on the LOGIN node; needs internet).
Uses the huggingface_hub Python API, so it does not depend on CLI flag syntax.
Files go to $HF_HOME (models, read later offline by from_pretrained) and $WORK/diffusiondb.
FLUX.1-schnell is gated: accept its licence on Hugging Face and run `hf auth login` once (SDXL is not gated).
Only the models listed in $MODELS (config.sh) are downloaded."""
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download

work = os.environ.get("WORK")
if not work or not os.environ.get("HF_HOME"):
    sys.exit("Run `source config.sh` first (WORK / HF_HOME not set).")

models = os.environ.get("MODELS", "sdxl flux").split()
print("models:", models, "(set MODELS in config.sh)")
# SDXL: the diffusers-format fp16 safetensors only (~7 GB instead of ~14 GB for fp32; runs load them in the run
# precision). fp32 weights from an older download are deleted, so the cache does not hold both.
if "sdxl" in models:
  path = snapshot_download("stabilityai/stable-diffusion-xl-base-1.0",
                           allow_patterns=["*.json", "*.txt", "tokenizer*/*", "*.fp16.safetensors"],
                           ignore_patterns=["sd_xl_base_1.0*", "sd_xl_offset*", "*.onnx*", "*openvino*"])
  for root, _, files in os.walk(path):
      for f in files:
          full = os.path.join(root, f)
          if f.endswith(".safetensors") and ".fp16." not in f and \
                  os.path.exists(os.path.join(root, f.replace(".safetensors", ".fp16.safetensors"))):
              blob = os.path.realpath(full)
              os.remove(full)
              if os.path.exists(blob):
                  os.remove(blob)
              print("removed fp32 copy:", os.path.relpath(full, path))
# FLUX.1-schnell: diffusers folders only, skip the single-file checkpoint and ae.safetensors (duplicates).
# Gated: accept the licence on its Hugging Face page and run `hf auth login` once.
if "flux" in models:
  snapshot_download("black-forest-labs/FLUX.1-schnell",
                  ignore_patterns=["flux1-schnell.safetensors", "ae.safetensors", "*.gguf"])
# DiffusionDB prompt metadata only (no images).
p = hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset",
                    local_dir=os.path.join(work, "diffusiondb"))
print("models in", os.environ["HF_HOME"], "| prompts metadata:", p)
