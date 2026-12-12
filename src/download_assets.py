"""Download the model weights and DiffusionDB prompt metadata (run on the LOGIN node; needs internet).
Uses the huggingface_hub Python API, so it does not depend on CLI flag syntax.
Files go to $HF_HOME (models, read later offline by from_pretrained) and $WORK/diffusiondb.
If a download asks for authentication, run `hf auth login` once (FLUX.1-schnell and SDXL are not gated)."""
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download

work = os.environ.get("WORK")
if not work or not os.environ.get("HF_HOME"):
    sys.exit("Run `source config.sh` first (WORK / HF_HOME not set).")

# SDXL: keep only the diffusers-format safetensors (bf16 is applied at load time).
snapshot_download("stabilityai/stable-diffusion-xl-base-1.0",
                  ignore_patterns=["*.ckpt", "*fp16*", "*.onnx*", "*openvino*", "*.msgpack", "*.bin",
                                   "sd_xl_base_1.0*.safetensors", "sd_xl_offset*"])
# FLUX.1-schnell: diffusers folders only, skip the single-file checkpoint and ae.safetensors (duplicates).
snapshot_download("black-forest-labs/FLUX.1-schnell",
                  ignore_patterns=["flux1-schnell.safetensors", "ae.safetensors", "*.gguf"])
# DiffusionDB prompt metadata only (no images).
p = hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset",
                    local_dir=os.path.join(work, "diffusiondb"))
print("models in", os.environ["HF_HOME"], "| prompts metadata:", p)
