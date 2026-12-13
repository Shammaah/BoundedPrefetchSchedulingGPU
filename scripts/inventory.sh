#!/bin/bash
# Memory and time inventory at one resolution: no VRAM cap, no prefetch, synchronous timing.
#   bash scripts/inventory.sh 1024    -> $RESULTS/inventory/sdxl_1024.json
source "$(dirname "$0")/_env.sh"
R=${1:?usage: scripts/inventory.sh <resolution>}
python src/inventory.py --model sdxl --res $R --out $RESULTS/inventory/sdxl_${R}.json
