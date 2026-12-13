"""Download SDXL (fp16 weights, ~7 GB) and the DiffusionDB prompt metadata. Needs internet; run once by setup.sh.
Models go to $HF_HOME (runs read them offline later), the metadata to $WORK/diffusiondb. SDXL is not gated."""
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download

work = os.environ.get("WORK")
if not work or not os.environ.get("HF_HOME"):
    sys.exit("Run `source config.sh` first (WORK / HF_HOME not set).")

# The diffusers-format fp16 safetensors only (~7 GB instead of ~14 GB for fp32; runs load them in the run
# precision). fp32 weights from an older download are deleted, so the cache does not hold both.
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
# DiffusionDB prompt metadata only (no images).
p = hf_hub_download("poloclub/diffusiondb", "metadata.parquet", repo_type="dataset",
                    local_dir=os.path.join(work, "diffusiondb"))
print("SDXL in", os.environ["HF_HOME"], "| prompts metadata:", p)
