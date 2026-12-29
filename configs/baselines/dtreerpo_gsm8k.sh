#!/bin/bash
# d-TreeRPO on GSM8K: official d-TreeRPO implementation + shared-protocol patch, artifacts/baselines/d-TreeRPO/dtreerpo.
# Shared protocol: DGA's GSM8K rollout budget (61,440 rollouts); checkpoints every ~3k rollouts, each scored on the dev split
# by baselines/dev_watch.sh (runs/dtreerpo_gsm8k/dev_curve.jsonl); paper/select_checkpoints.py picks the test checkpoint.
# 2 GPUs as run (gradient accumulation 4 keeps the official global batch).
# usage: bash configs/baselines/dtreerpo_gsm8k.sh [GPUS=0,1] [PORT=29633]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
GPUS=${1:-0,1}; PORT=${2:-29633}
bash baselines/run_bl.sh dtreerpo gsm8k "$GPUS" "$PORT" 61600 runs/dtreerpo_gsm8k
