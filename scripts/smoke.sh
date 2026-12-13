#!/bin/bash
# Checks the whole stack on 2 prompts: the reference run and our executor (depth_1) must give the same images.
source "$(dirname "$0")/_env.sh"
set -e
python src/preflight.py
R=$(echo $SDXL_RES | awk '{print $1}')       # smallest configured resolution: quickest
IMG=$RESULTS/images; rm -rf $IMG/smoke_*
python src/run_one.py sdxl resident $R 0 --n 2 --no-count --save-images $IMG/smoke_resident --out $RESULTS/smoke.jsonl
REF=smoke_resident
if ! ls $IMG/smoke_resident/*.png >/dev/null 2>&1; then  # small GPU: SDXL never fits resident (recorded as oom)
  echo "SDXL does not fit resident on this GPU: sequential offload is the reference"
  python src/run_one.py sdxl sequential $R 0 --n 2 --no-count --save-images $IMG/smoke_sequential --out $RESULTS/smoke.jsonl
  REF=smoke_sequential
fi
python src/run_one.py sdxl depth_1 $R 0 --n 2 --save-images $IMG/smoke_depth1 --out $RESULTS/smoke.jsonl
python src/compare_images.py $IMG/$REF $IMG/smoke_depth1
grep -o '"mode": "[^"]*"\|"status": "[^"]*"\|"error": "[^"]*"\|"ring_overflow": [0-9.]*' $RESULTS/smoke.jsonl | tail -9
