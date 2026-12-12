"""Step 1: fixed DiffusionDB prompt subset.  python src/prepare_prompts.py --parquet $WORK/diffusiondb/metadata.parquet"""
import argparse, hashlib, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=f"{ROOT}/configs/diffusiondb_subset.jsonl")
a = ap.parse_args()

df = pd.read_parquet(a.parquet, columns=["prompt", "prompt_nsfw"])
df = df[(df.prompt_nsfw < 0.1) & df.prompt.str.len().between(20, 300)]
df = df.drop_duplicates("prompt").sample(n=a.n, random_state=a.seed)
with open(a.out, "w") as f:
    for i, p in enumerate(df.prompt):
        f.write(json.dumps({"id": i, "prompt": p.strip()}) + "\n")
sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
open(a.out + ".sha256", "w").write(f"{sha}  {os.path.basename(a.out)}\n")   # checked with: sha256sum -c
print("wrote", a.out, "sha256", sha, "->", a.out + ".sha256")
