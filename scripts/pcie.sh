#!/bin/bash
# PCIe bandwidth / latency curve (pinned vs pageable, idle vs busy GPU) -> $RESULTS/pcie.json
source "$(dirname "$0")/_env.sh"
python src/pcie_bench.py --out $RESULTS/pcie.json
