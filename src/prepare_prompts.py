"""Fixed DiffusionDB prompt subset.  python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet
Keeps prompts that are safe (prompt_nsfw < 0.1), non-trivial (>= 20 characters), unique, and fit SDXL's CLIP text
encoder without truncation (<= 77 tokens incl. start/end). Shuffled with a fixed seed, the first N that pass are kept,
so the subset is reproducible; its SHA256 is saved next to it and recorded in every result."""
import argparse, hashlib, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-tokens", type=int, default=77, help="CLIP context length (SDXL truncates beyond it)")
ap.add_argument("--out", default=f"{ROOT}/configs/diffusiondb_subset.jsonl")
a = ap.parse_args()

from transformers import CLIPTokenizer   # SDXL's own tokenizer, from the model cache filled by download_assets.py
tok = CLIPTokenizer.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="tokenizer")

df = pd.read_parquet(a.parquet, columns=["prompt", "prompt_nsfw"])
df["prompt"] = df.prompt.str.strip()
df = df[(df.prompt_nsfw < 0.1) & (df.prompt.str.len() >= 20)].drop_duplicates("prompt")
df = df.sample(frac=1, random_state=a.seed)
keep, seen = [], 0
for p in df.prompt:
    seen += 1
    if len(tok(p).input_ids) <= a.max_tokens:
        keep.append(p)
        if len(keep) == a.n:
            break
if len(keep) < a.n:
    raise SystemExit(f"only {len(keep)} prompts pass the filters")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    for i, p in enumerate(keep):
        f.write(json.dumps({"id": i, "prompt": p}) + "\n")
sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
open(a.out + ".sha256", "w").write(f"{sha}  {os.path.basename(a.out)}\n")   # checked with: sha256sum -c
print(f"wrote {a.out}: {a.n} prompts (checked {seen}, <= {a.max_tokens} CLIP tokens), sha256 {sha}")
