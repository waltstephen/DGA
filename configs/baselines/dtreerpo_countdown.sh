#!/bin/bash
# d-TreeRPO on Countdown: official d-TreeRPO implementation + shared-protocol patch, artifacts/baselines/d-TreeRPO/dtreerpo.
# Shared protocol: DGA's Countdown rollout budget (38,400 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/dtreerpo_countdown/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/dtreerpo_countdown.sh [GPUS=0,1] [PORT=29632]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29632}
bash baselines/run_bl.sh dtreerpo countdown "$GPUS" "$PORT" 60000 runs/dtreerpo_countdown
