#!/bin/bash
# wd1 on code: official wd1 implementation (trainer wll_d1_neg) + shared-protocol patch, artifacts/baselines/wd1.
# Shared protocol: DGA's code rollout budget (15,360 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/wd1_code/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 8 GPUs as run (gradient accumulation 1 keeps the official global batch).
# usage: bash configs/baselines/wd1_code.sh [GPUS=0,1,2,3,4,5,6,7] [PORT=29721]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1,2,3,4,5,6,7}; PORT=${2:-29721}
bash baselines/run_bl.sh wd1 code "$GPUS" "$PORT" 15360 runs/wd1_code
